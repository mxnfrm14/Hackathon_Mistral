"""Agent round: anti-leakage, metrics, runner, guards and the full pipeline (offline)."""

from __future__ import annotations

import json
import threading

import pandas as pd
import pytest

from ration.agents.round2.data import LeakageError, Snapshot, VisibleData
from ration.agents.round2.fixture import FixtureBakeryProvider
from ration.agents.round2.forecasts import build_forecasts
from ration.agents.round2.guards import apply_guards
from ration.agents.round2.llm_client import LLMReply, ToolCallRequest
from ration.agents.round2.metrics import Context, compute
from ration.agents.round2.pipeline import run_round
from ration.agents.round2.roles import EVENTS, PLANNER, SPECIALIST_SPECS
from ration.agents.round2.runner import AgentError, run_agent
from ration.agents.round2.schemas import AgentBrief, BusinessPlan, Decision, EventsNote
from ration.agents.round2.store import save_json
from ration.agents.round2.tools import TOOLS, call_tool

AS_OF = pd.Timestamp("2021-12-13 06:00", tz="UTC")


def naive(values, horizon, covariates):
    """Seasonal-naive stand-in for Timestral (52 weeks back, else last value)."""
    out = []
    for i in range(horizon):
        j = len(values) - 52 + i
        v = values[j] if 0 <= j < len(values) and values[j] is not None else values[-1]
        out.append(v or 0.0)
    return {"p10": [x * 0.85 for x in out], "p50": out, "p90": [x * 1.15 for x in out]}


@pytest.fixture(scope="module")
def provider():
    return FixtureBakeryProvider()


@pytest.fixture
def ctx(provider):
    view = VisibleData(provider, AS_OF)
    return Context(view, build_forecasts(view, 8, naive, model="naive"))


# -- anti-leakage -------------------------------------------------------------------------
def test_visible_data_never_serves_rows_after_as_of(provider):
    view = VisibleData(provider, AS_OF)
    for kind in ("sales", "usage", "price"):
        frame = view.history(kind)
        assert not frame.empty
        assert (frame["issued_at"] <= AS_OF).all()
    assert view.watermark <= AS_OF
    # the full provider does hold later rows, so the filter is doing real work
    assert (provider.sales_history()["issued_at"] > AS_OF).any()


def test_forecaster_only_receives_visible_weeks(provider):
    seen: list[int] = []

    def spy(values, horizon, covariates):
        seen.append(len(values))
        assert covariates is not None and len(covariates[0]) == len(values) + horizon
        return naive(values, horizon, covariates)

    view = VisibleData(provider, AS_OF)
    fs = build_forecasts(view, 8, spy)
    sales = provider.sales_history()
    visible_weeks = sales.loc[
        (sales["product"] == "baguette") & (sales["issued_at"] <= AS_OF)
    ].shape[0]
    assert seen and max(seen) == visible_weeks
    fc = fs.get("sales", "baguette")
    assert fc.issued_at == AS_OF
    # the first forecast week is the one right after the last week known at AS_OF
    assert (
        pd.Timestamp(fc.points[0]["target_week"]).tz_localize("UTC") + pd.Timedelta(days=7, hours=6)
        > AS_OF
    )


class _LeakyProvider(FixtureBakeryProvider):
    def finance(self, as_of):
        return Snapshot(as_of + pd.Timedelta(days=1), {"cash_available_eur": 1.0})


def test_snapshot_from_the_future_raises_and_is_not_swallowed_by_tools():
    view = VisibleData(_LeakyProvider(), AS_OF)
    ctx = Context(view, build_forecasts(view, 8, naive))
    with pytest.raises(LeakageError):
        call_tool(ctx, "get_finance", {})


def test_naive_issued_at_is_rejected(provider):
    with pytest.raises(ValueError):
        VisibleData(provider, pd.Timestamp("2021-12-13"))


# -- metrics and tools --------------------------------------------------------------------
def test_need_vs_stock_is_forecast_minus_stock(ctx):
    r = compute(ctx, "need_vs_stock", "butter")
    assert r["to_buy_p50"] == pytest.approx(max(0, r["need_p50_horizon"] - r["stock"]), abs=0.02)
    assert r["to_buy_p90"] >= r["to_buy_p50"]


def test_staff_gap_detects_the_galette_rush(ctx):
    r = compute(ctx, "staff_hours_gap", "staff")
    assert r["weeks_short_p50"], "galette weeks need more than the 140 h available"
    assert r["extra_cost_p50_eur"] == pytest.approx(r["total_gap_hours_p50"] * 24.0, abs=0.1)


def test_event_effect_compares_forecast_with_last_event(ctx):
    r = call_tool(
        ctx,
        "measure_event_effect",
        {"event": "galette_season", "kind": "sales", "item": "galette_des_rois"},
    )
    assert r["past_years"] and r["past_years"][0]["year"] == 2021
    assert r["upcoming_forecast"]["vs_last_event_mean_ratio"] is not None


def test_bad_tool_arguments_come_back_as_errors(ctx):
    assert "error" in call_tool(ctx, "compute_metric", {"metric": "nope", "item": "butter"})
    assert "error" in call_tool(ctx, "get_forecast", {"kind": "sales", "item": "caviar"})
    assert "error" in call_tool(ctx, "missing_tool", {})


def test_every_agent_uses_registered_tools_only():
    for spec in [EVENTS, PLANNER, *SPECIALIST_SPECS.values()]:
        assert set(spec.tools) <= set(TOOLS), spec.name
    assert PLANNER.tools == ()


# -- scripted LLM -------------------------------------------------------------------------
class ScriptedLLM:
    """`script` maps an agent title (as in "You are the <title> agent") to its replies:
    a list of (tool, args) is a tool-call turn, a dict is the final JSON answer."""

    model = "scripted"

    def __init__(self, script: dict[str, list]):
        self.script = {k: list(v) for k, v in script.items()}
        self.order: list[str] = []
        self.tasks: dict[str, str] = {}
        self._lock = threading.Lock()

    def _agent(self, messages) -> str:
        system = messages[0]["content"]
        for name in self.script:
            if f"You are the {name} agent" in system or f"You are the {name} of" in system:
                return name
        raise AssertionError("unknown agent")

    def complete(self, messages, tools=None):
        name = self._agent(messages)
        with self._lock:
            self.order.append(name)
            self.tasks.setdefault(name, messages[1]["content"])
            step = self.script[name].pop(0)
        usage = {"input": 100, "output": 20, "total": 120}
        if isinstance(step, list):
            calls = [ToolCallRequest(f"{name}-{i}", t, a) for i, (t, a) in enumerate(step)]
            return LLMReply(content="", tool_calls=calls, usage=usage, cost_usd=0.001)
        return LLMReply(content=json.dumps(step), usage=usage, cost_usd=0.001)


def brief(agent, verdict="CALM", findings=(), events=("christmas",), **kw):
    return {
        "agent": agent,
        "verdict": verdict,
        "confidence": 0.7,
        "metrics_chosen": [],
        "findings": list(findings),
        "events_considered": [{"event": e, "impact": "noted"} for e in events],
        "rationale": "ok",
        **kw,
    }


EVENTS_NOTE = {
    "events": [
        {
            "event": "galette_season",
            "start": "2022-01-01",
            "end": "2022-01-31",
            "weeks_until_start": 2,
            "affected_items": ["butter"],
            "forecast_captures_it": "PARTLY",
            "expected_effect": "galette rush",
        }
    ],
    "summary": "GALETTE-MARKER rush in January",
    "confidence": 0.8,
}
TITLES = {
    "yield_finance": "Yield & Finance",
    "quality": "Quality",
    "market": "Market",
    "storage": "Storage",
    "staffing": "Staffing",
}


def full_script(verdicts: dict[str, str], plan: dict) -> dict[str, list]:
    script = {"Events": [[("get_event_calendar", {})], EVENTS_NOTE], "Planner": [plan]}
    for name, title in TITLES.items():
        script[title] = [[("list_items", {})], brief(name, verdicts.get(name, "CALM"))]
    return script


def test_runner_refuses_metric_outside_the_agent_catalog(ctx):
    llm = ScriptedLLM(
        {
            "Staffing": [
                [("compute_metric", {"metric": "expiry_risk", "item": "butter"})],
                [("compute_metric", {"metric": "staff_hours_gap", "item": "staff"})],
                brief("staffing"),
            ]
        }
    )
    run = run_agent(
        SPECIALIST_SPECS["staffing"], "go", llm, ctx, forced_fields={"agent": "staffing"}
    )
    assert "error" in run.tool_log[0]["result"]
    assert "weeks" in run.tool_log[1]["result"]


def test_runner_flags_invented_numbers(ctx):
    invented = brief(
        "storage",
        key_numbers=[],
        metrics_chosen=[{"metric": "cover_weeks", "item": "butter", "why": "x", "value": 123456.0}],
    )
    llm = ScriptedLLM({"Storage": [[("get_stock", {})], invented]})
    run = run_agent(SPECIALIST_SPECS["storage"], "go", llm, ctx, forced_fields={"agent": "storage"})
    assert 123456.0 in run.ungrounded_numbers


def test_runner_gives_up_after_max_iterations(ctx):
    llm = ScriptedLLM({"Market": [[("list_items", {})]] + ["not json"] * 5})
    llm.script["Market"] = [[("list_items", {})]] + [{"bad": 1}] * 3
    with pytest.raises(AgentError):
        run_agent(SPECIALIST_SPECS["market"], "go", llm, ctx, max_iterations=4)


# -- guards -------------------------------------------------------------------------------
def _plan(decision="ACT", recs=(), **kw) -> BusinessPlan:
    return BusinessPlan.model_validate(
        {
            "decision": decision,
            "summary": "s christmas galette_season",
            "recommendations": list(recs),
            "rejected_alternatives": [{"option": "wait", "reason": "r"}],
            **kw,
        }
    )


def _rec(item="butter", qty=100.0, kind="PURCHASE", **kw):
    return {
        "kind": kind,
        "item": item,
        "action": "buy",
        "quantity": qty,
        "unit": "kg",
        "week": 2,
        "priority": "HIGH",
        "rationale": "r",
        **kw,
    }


def _briefs(**verdicts):
    return {n: AgentBrief.model_validate(brief(n, verdicts.get(n, "CALM"))) for n in TITLES}


def _guard(plan, briefs, **kw):
    ing = {i.name: i for i in FixtureBakeryProvider().ingredients()}
    args = {
        "ingredients": ing,
        "free_capacity_kg": {"cold": 200.0, "dry": 2000.0},
        "events_in_horizon": ["christmas"],
        "events_note": EventsNote.model_validate(EVENTS_NOTE),
    }
    args.update(kw)
    return apply_guards(plan, briefs, **args)


def test_unanimous_calm_forces_no_action():
    out = _guard(_plan(recs=[_rec()]), _briefs())
    assert out.decision == Decision.NO_ACTION and out.recommendations == []
    assert out.status == "PENDING_HUMAN"


def test_blocked_item_purchase_is_removed():
    briefs = _briefs(storage="ACT")
    briefs["quality"] = AgentBrief.model_validate(
        brief(
            "quality",
            "BLOCKED",
            findings=[{"item": "cream", "verdict": "BLOCKED", "note": "spoils"}],
        )
    )
    out = _guard(_plan(recs=[_rec("cream", 10, unit="l"), _rec("flour", 50)]), briefs)
    assert [r.item for r in out.recommendations] == ["flour"]
    assert any("cream" in w for w in out.watch_list)


def test_unknown_item_removed_and_capacity_flagged():
    out = _guard(_plan(recs=[_rec("caviar"), _rec("butter", 500)]), _briefs(storage="ACT"))
    assert [r.item for r in out.recommendations] == ["butter"]
    assert any("exceeds the free cold capacity" in n for n in out.guard_notes)


def test_act_without_recommendation_becomes_no_action():
    out = _guard(_plan(recs=[_rec("caviar")]), _briefs(market="WATCH"))
    assert out.decision == Decision.NO_ACTION


def test_ignored_events_are_flagged():
    briefs = _briefs(storage="ACT")
    briefs["market"] = AgentBrief.model_validate(brief("market", "WATCH", events=()))
    out = _guard(
        _plan(recs=[_rec()], summary="nothing"),
        briefs,
        events_in_horizon=["christmas", "chandeleur"],
    )
    assert any("market ignored the events" in n for n in out.guard_notes)
    assert any("did not address events" in n for n in out.guard_notes)


def test_missing_events_note_and_brief_are_flagged():
    briefs = _briefs(storage="ACT")
    del briefs["staffing"]
    out = _guard(
        _plan(recs=[_rec(kind="STAFFING", item="staff", unit="h")]), briefs, events_note=None
    )
    assert out.recommendations == []
    assert any("events note missing" in n for n in out.guard_notes)
    assert any("briefs missing" in n for n in out.guard_notes)


# -- full round ---------------------------------------------------------------------------
def test_round_runs_events_first_then_specialists_then_planner(provider, tmp_path):
    plan = {
        "decision": "ACT",
        "summary": "Prepare galette_season and christmas.",
        "recommendations": [_rec("butter", 100.0, related_event="galette_season")],
        "rejected_alternatives": [{"option": "wait", "reason": "price"}],
    }
    llm = ScriptedLLM(full_script({"storage": "ACT"}, plan))
    result = run_round(provider, AS_OF, llm, forecaster=naive, trace=False, run_id="t1")

    assert llm.order[0] == "Events" and llm.order[-1] == "Planner"
    for title in TITLES.values():
        assert "GALETTE-MARKER" in llm.tasks[title], "specialists must read the events note"
    assert "Facts sheet" in llm.tasks["Planner"]
    assert set(result.briefs) == set(TITLES)
    assert result.plan.status == "PENDING_HUMAN"
    assert result.plan.decision == Decision.ACT
    assert result.cost_usd == pytest.approx(0.013)  # 13 scripted LLM calls
    payload = json.loads(save_json(result, tmp_path).read_text())
    assert payload["run_id"] == "t1" and payload["provenance"]["stock"].startswith("FICTIONAL")
    assert all(s["issued_at"] == AS_OF.isoformat() for s in payload["forecasts"]["series"])


def test_round_all_calm_gives_no_action(provider):
    plan = {
        "decision": "ACT",
        "summary": "x",
        "recommendations": [_rec()],
        "rejected_alternatives": [],
    }
    result = run_round(
        provider, AS_OF, ScriptedLLM(full_script({}, plan)), forecaster=naive, trace=False
    )
    assert result.plan.decision == Decision.NO_ACTION
    assert result.plan.recommendations == []


def test_failed_specialist_is_reported_not_fatal(provider):
    plan = {
        "decision": "NO_ACTION",
        "summary": "x",
        "recommendations": [],
        "rejected_alternatives": [],
    }
    script = full_script({"storage": "ACT"}, plan)
    script["Market"] = [[("list_items", {})]] + [{"bad": 1}] * 10
    result = run_round(provider, AS_OF, ScriptedLLM(script), forecaster=naive, trace=False)
    assert "market" in result.errors and "market" not in result.briefs
    assert any("briefs missing" in n for n in result.plan.guard_notes)


class _FlakyPlannerLLM(ScriptedLLM):
    """Times out on the planner's first call(s), like a slow reasoning model."""

    def __init__(self, script, failures: int):
        super().__init__(script)
        self.failures = failures

    def complete(self, messages, tools=None):
        if self._agent(messages) == "Planner" and self.failures > 0:
            self.failures -= 1
            raise TimeoutError("The read operation timed out")
        return super().complete(messages, tools)


def test_planner_timeout_is_retried_once_then_fatal(provider):
    plan = {
        "decision": "ACT",
        "summary": "Prepare galette_season and christmas.",
        "recommendations": [_rec("butter", 100.0, related_event="galette_season")],
        "rejected_alternatives": [],
    }
    llm = _FlakyPlannerLLM(full_script({"storage": "ACT"}, plan), failures=1)
    result = run_round(provider, AS_OF, llm, forecaster=naive, trace=False)
    assert result.plan.decision == Decision.ACT
    assert "TimeoutError" in result.errors["planner_retry"]  # the retry is reported, not hidden

    llm = _FlakyPlannerLLM(full_script({"storage": "ACT"}, plan), failures=2)
    with pytest.raises(TimeoutError):
        run_round(provider, AS_OF, llm, forecaster=naive, trace=False)


class _OutageLLM(ScriptedLLM):
    """The API fails (not the agent) for the named agents."""

    def __init__(self, script, down: set[str]):
        super().__init__(script)
        self.down = down

    def complete(self, messages, tools=None):
        if self._agent(messages) in self.down:
            raise ConnectionError("API error occurred: Status 520")
        return super().complete(messages, tools)


def test_api_failure_of_one_agent_does_not_abort_the_round(provider):
    plan = {
        "decision": "ACT",
        "summary": "Prepare galette_season and christmas.",
        "recommendations": [_rec("butter", 100.0, related_event="galette_season")],
        "rejected_alternatives": [],
    }
    llm = _OutageLLM(full_script({"yield_finance": "ACT"}, plan), down={"Events", "Storage"})
    result = run_round(provider, AS_OF, llm, forecaster=naive, trace=False)
    assert result.events_note is None and "storage" not in result.briefs
    assert result.errors["storage"].startswith("ConnectionError")
    assert result.errors["events"].startswith("ConnectionError")
    assert result.plan.status == "PENDING_HUMAN"
    notes = " ".join(result.plan.guard_notes)
    assert "briefs missing" in notes and "events note missing" in notes
