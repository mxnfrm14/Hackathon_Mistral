import pytest

from ration.agents.pipeline import run_pipeline
from ration.agents.roles import AUDITOR_SPECS, CONTRARIAN_SPEC
from ration.agents.shared.runner import AgentError, run_agent, ungrounded
from ration.agents.shared.schemas import AgentBrief, Conclusion, Decision, Verdict
from ration.conclusion.guards import apply_guards

from .conftest import AS_OF, ScriptedLLM


def brief(agent, verdict="CALM", **kw):
    return {
        "agent": agent,
        "product": "poultry",
        "verdict": verdict,
        "confidence": 0.7,
        "key_numbers": [],
        "rationale": "ok",
        **kw,
    }


def test_every_agent_only_uses_registered_tools():
    from ration.agents.shared.tools import TOOLS

    for spec in [*AUDITOR_SPECS.values(), CONTRARIAN_SPEC]:
        assert set(spec.tools) <= set(TOOLS), spec.name
        assert "never" in spec.system_prompt.lower()


def test_runner_calls_tools_then_returns_brief(dp):
    stock = dp.stock_state("poultry")["stock_kg"]
    llm = ScriptedLLM(
        {
            "Storage": [
                [("get_stock_state", {"product": "poultry"})],
                brief(
                    "storage",
                    "BUY_RISKY",
                    key_numbers=[
                        {"label": "stock_kg", "value": stock, "source": "get_stock_state"}
                    ],
                ),
            ]
        }
    )
    run = run_agent(
        AUDITOR_SPECS["storage"], "audit", llm, dp, {"agent": "storage", "product": "poultry"}
    )
    assert isinstance(run.output, AgentBrief)
    assert run.output.verdict == Verdict.BUY_RISKY
    assert run.tool_log[0]["tool"] == "get_stock_state"
    assert run.ungrounded_numbers == []
    assert run.usage["total"] == 30


def test_runner_refuses_answer_without_tools_and_foreign_tools(dp):
    llm = ScriptedLLM(
        {
            "Quality": [
                brief("quality"),  # no tool called yet -> rejected
                [("get_staff_roster", {})],  # not a quality tool -> error result
                [("get_product_constraints", {"product": "poultry"})],
                "not json at all",  # invalid -> retried
                brief(
                    "quality", key_numbers=[{"label": "made_up", "value": 123456, "source": "x"}]
                ),
            ]
        }
    )
    run = run_agent(
        AUDITOR_SPECS["quality"], "audit", llm, dp, {"agent": "quality", "product": "poultry"}
    )
    assert "error" in run.tool_log[0]["result"]
    assert run.ungrounded_numbers == [123456.0]
    assert run.iterations == 5


def test_runner_gives_up_after_max_iterations(dp):
    llm = ScriptedLLM({"Market": [[("get_calendar", {})]] * 3})
    with pytest.raises(AgentError):
        run_agent(AUDITOR_SPECS["market"], "audit", llm, dp, max_iterations=3)


def test_ungrounded_tolerates_rounding():
    assert ungrounded([12.35, 99.0], [{"a": 12.3456}]) == [99.0]


def _conclusion(decision, orders=None):
    return Conclusion(product="poultry", decision=decision, rationale="r", orders=orders or [])


def test_guard_unanimous_calm_forces_no_action():
    briefs = {a: AgentBrief(**brief(a)) for a in AUDITOR_SPECS}
    out = apply_guards(
        _conclusion(
            Decision.BUY_NOW, [{"product": "poultry", "weeks_plan": [{"week": 0, "kg": 50}]}]
        ),
        briefs,
    )
    assert out.decision == Decision.NO_ACTION and out.orders == []
    assert out.guard_notes


def test_guard_blocked_brief_forbids_buy_now():
    briefs = {a: AgentBrief(**brief(a, "BUY_FAVORABLE")) for a in AUDITOR_SPECS}
    briefs["quality"] = AgentBrief(**brief("quality", "BLOCKED"))
    assert apply_guards(_conclusion(Decision.BUY_NOW), briefs).decision == Decision.ESCALATE
    assert apply_guards(_conclusion(Decision.STAGGER), briefs).decision == Decision.STAGGER


def test_guard_missing_brief_forbids_buy_now():
    briefs = {a: AgentBrief(**brief(a, "BUY_FAVORABLE")) for a in AUDITOR_SPECS if a != "market"}
    assert apply_guards(_conclusion(Decision.BUY_NOW), briefs).decision == Decision.ESCALATE


def test_pipeline_end_to_end_with_contrarian_revision(dp):
    first_tool = {
        "Yield": ("get_finance_snapshot", {}),
        "Market": ("get_calendar", {}),
        "Quality": ("get_product_constraints", {"product": "poultry"}),
        "Storage": ("get_stock_state", {"product": "poultry"}),
        "Staffing": ("get_staff_roster", {}),
    }
    verdicts = {
        "Yield": "BUY_FAVORABLE",
        "Market": "BUY_FAVORABLE",
        "Quality": "BLOCKED",
        "Storage": "BUY_RISKY",
        "Staffing": "BUY_RISKY",
    }
    script = {n: [[first_tool[n]], brief(n.lower(), verdicts[n])] for n in first_tool}
    script["Planner"] = [
        {
            "decision": "BUY_NOW",
            "rationale": "price rises",
            "orders": [
                {"product": "poultry", "channel": "metro", "weeks_plan": [{"week": 0, "kg": 300}]}
            ],
            "rejected_alternatives": [{"option": "NO_ACTION", "reason": "peak"}],
        },
        {
            "decision": "STAGGER",
            "rationale": "shelf life",
            "answer_to_contrarian": "agreed",
            "orders": [
                {
                    "product": "poultry",
                    "weeks_plan": [{"week": 1, "kg": 100}, {"week": 2, "kg": 100}],
                }
            ],
            "rejected_alternatives": [{"option": "BUY_NOW", "reason": "quality BLOCKED"}],
        },
    ]
    script["Contrarian"] = [
        {
            "stance": "OBJECT",
            "confidence": 0.8,
            "strongest_alternative": "STAGGER",
            "objections": [
                {
                    "target": "quality",
                    "claim": "buy 300 kg now",
                    "counter_argument": "shelf life is 10 days",
                    "severity": "HIGH",
                }
            ],
        }
    ]
    llm = ScriptedLLM(script)
    res = run_pipeline("poultry", AS_OF, llm, dp)
    assert set(res.briefs) == set(AUDITOR_SPECS)
    assert res.draft.decision == Decision.BUY_NOW
    assert res.challenge.challenged_decision == Decision.BUY_NOW
    assert res.final.decision == Decision.STAGGER
    assert res.final.status == "PENDING_HUMAN"
    assert any("contrarian" in n for n in res.final.guard_notes)
    d = res.to_dict()
    assert d["is_synthetic"] and d["usage"]["total"] > 0


def test_pipeline_rejects_unknown_product(dp):
    with pytest.raises(KeyError):
        run_pipeline("caviar", AS_OF, ScriptedLLM({}), dp)
