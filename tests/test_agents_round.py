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


# -- guards: bounds and robustness added after the 2026-12-05 review ------------------------
FACTS = {
    "ingredients": {
        "butter": {
            "need_vs_stock": {"need_p50_horizon": 480.0, "to_buy_p90": 120.0},
            "price_trend": {"last_price_eur": 9.0},
            "expiry_risk": {"max_weeks_to_buy_ahead": 8},
        },
        "cream": {
            "need_vs_stock": {"need_p50_horizon": 80.0, "to_buy_p90": 90.0},
            "price_trend": {"last_price_eur": 4.0},
            "expiry_risk": {"max_weeks_to_buy_ahead": 1},
        },
        "flour": {
            "need_vs_stock": {"need_p50_horizon": 4000.0, "to_buy_p90": 0.0},
            "price_trend": {"last_price_eur": 0.7},
            "expiry_risk": {"max_weeks_to_buy_ahead": 25},
        },
    },
    "staff": {"weeks": [{"gap_p90": 0.0}] * 6 + [{"gap_p90": 20.0}, {"gap_p90": 10.0}]},
    "finance": {"cash_available_eur": 1000.0},
}


def test_calm_briefs_force_no_action_even_when_an_agent_failed():
    briefs = _briefs()
    del briefs["market"]
    out = _guard(_plan(recs=[_rec("flour", 1_000_000)]), briefs)
    assert out.decision == Decision.NO_ACTION and out.recommendations == []


def test_notes_written_by_the_llm_are_dropped():
    plan = _plan(recs=[_rec()], guard_notes=["All deterministic checks passed."])
    out = _guard(plan, _briefs(storage="ACT"))
    assert not any("checks passed" in n for n in out.guard_notes)


def test_quantities_are_bounded_by_the_facts_sheet():
    recs = [
        _rec("butter", 1_000_000, estimated_cost_eur=9_000_000),
        _rec("flour", 50),  # stock already covers the P90 need
        _rec("cream", 0, unit="l"),
        _rec("staff", 500, kind="STAFFING", unit="h"),
    ]
    out = _guard(_plan(recs=recs), _briefs(storage="ACT"), facts=FACTS)
    by_item = {r.item: r for r in out.recommendations}
    assert set(by_item) == {"butter", "staff"}
    assert by_item["butter"].quantity == 120.0
    assert by_item["butter"].estimated_cost_eur == pytest.approx(1080.0)
    assert by_item["staff"].quantity == 30.0
    assert any("above the cash available" in n for n in out.guard_notes)  # 120 kg x 9 EUR


def test_staffing_is_removed_when_there_is_no_gap():
    facts = {**FACTS, "staff": {"weeks": [{"gap_p90": 0.0}] * 8}}
    out = _guard(
        _plan(recs=[_rec("staff", 40, kind="STAFFING", unit="h")]),
        _briefs(staffing="ACT"),
        facts=facts,
    )
    assert out.recommendations == [] and out.decision == Decision.NO_ACTION


def test_zone_capacity_is_checked_across_purchases_and_shelf_life_is_flagged():
    recs = [_rec("butter", 118), _rec("cream", 90, unit="l")]  # 200 kg free in the cold room
    out = _guard(_plan(recs=recs), _briefs(storage="ACT"), facts=FACTS)
    assert len(out.recommendations) == 2
    assert any("exceeds the free cold capacity" in n for n in out.guard_notes)
    assert any("cream" in n and "shelf life" in n for n in out.guard_notes)


def test_blocked_zone_or_label_removes_the_purchase_and_blocked_verdict_is_flagged():
    ing = {i.name: i for i in FixtureBakeryProvider().ingredients()}
    briefs = _briefs(market="ACT")
    briefs["storage"] = AgentBrief.model_validate(
        brief(
            "storage",
            "BLOCKED",
            findings=[{"item": "Cold", "verdict": "BLOCKED", "note": "cold room is full"}],
        )
    )
    briefs["quality"] = AgentBrief.model_validate(
        brief(
            "quality",
            "WATCH",
            findings=[{"item": ing["sugar"].label, "verdict": "BLOCKED", "note": "x"}],
        )
    )
    briefs["yield_finance"] = AgentBrief.model_validate(
        brief(
            "yield_finance",
            "BLOCKED",
            alert="cash exceeded",
            findings=[{"item": "cash", "verdict": "BLOCKED", "note": "no cash"}],
        )
    )
    recs = [_rec("butter", 10), _rec("sugar", 10), _rec("flour", 10)]
    out = _guard(_plan(recs=recs), briefs)
    assert [r.item for r in out.recommendations] == ["flour"]
    assert any("yield_finance is BLOCKED overall" in n for n in out.guard_notes)


# -- forecasts: every series is anchored on the decision week ------------------------------
class _LaggingPrices(FixtureBakeryProvider):
    """Prices published three weeks late, like a monthly market line."""

    lag_weeks = 3

    def price_history(self):
        frame = super().price_history()
        cutoff = AS_OF - pd.Timedelta(weeks=self.lag_weeks)
        return frame.loc[frame["issued_at"] <= cutoff]


def test_lagging_series_still_starts_on_the_decision_week():
    asked: dict[int, int] = {}

    def spy(values, steps, covariates):
        asked[len(values)] = steps
        assert covariates is not None and len(covariates[0]) == len(values) + steps
        return naive(values, steps, covariates)

    fs = build_forecasts(VisibleData(_LaggingPrices(), AS_OF), 8, spy)
    price, usage = fs.get("price", "butter"), fs.get("usage", "butter")
    assert [p["target_week"] for p in price.points] == [p["target_week"] for p in usage.points]
    assert price.points[0]["target_week"] == "2021-12-13"
    assert price.points[0]["lead_weeks"] == 4 and usage.points[0]["lead_weeks"] == 1
    assert set(asked.values()) == {8, 11}  # the gap weeks are forecast, then dropped


def test_stale_series_is_an_error_not_a_misdated_forecast():
    class Stale(_LaggingPrices):
        lag_weeks = 20

    fs = build_forecasts(VisibleData(Stale(), AS_OF), 8, naive)
    assert fs.get("price", "butter") is None
    assert "stale" in fs.errors["price:butter"]
    assert fs.get("usage", "butter") is not None


# -- pipeline: one failure never loses the round -------------------------------------------
class _Flaky(ScriptedLLM):
    def __init__(self, script, broken: str):
        super().__init__(script)
        self.broken = broken

    def complete(self, messages, tools=None):
        if self._agent(messages) == self.broken:
            raise TimeoutError("mistral timed out")
        return super().complete(messages, tools)


_ACT_PLAN = {
    "decision": "ACT",
    "summary": "Prepare galette_season and christmas.",
    "recommendations": [_rec("butter", 100.0, related_event="galette_season")],
    "rejected_alternatives": [{"option": "wait", "reason": "price"}],
}


def test_transport_error_in_one_specialist_is_not_fatal(provider):
    llm = _Flaky(full_script({"storage": "ACT"}, _ACT_PLAN), broken="Market")
    result = run_round(provider, AS_OF, llm, forecaster=naive, trace=False)
    assert "TimeoutError" in result.errors["market"]
    assert set(result.briefs) == set(TITLES) - {"market"}
    assert result.plan.status == "PENDING_HUMAN"


def test_planner_failure_keeps_the_briefs_and_gives_no_action(provider, tmp_path):
    llm = _Flaky(full_script({"storage": "ACT"}, _ACT_PLAN), broken="Planner")
    result = run_round(provider, AS_OF, llm, forecaster=naive, trace=False, run_id="t-planner")
    assert result.plan.decision == Decision.NO_ACTION and result.plan.recommendations == []
    assert any("planner failed" in n for n in result.plan.guard_notes)
    payload = json.loads(save_json(result, tmp_path).read_text())
    assert set(payload["briefs"]) == set(TITLES) and "planner" in payload["errors"]


def test_leakage_still_stops_the_round():
    plan = {**_ACT_PLAN}
    script = full_script({"storage": "ACT"}, plan)
    script["Yield & Finance"] = [[("get_finance", {})], brief("yield_finance")]
    with pytest.raises(LeakageError):
        run_round(_LeakyProvider(), AS_OF, ScriptedLLM(script), forecaster=naive, trace=False)


# -- round 1 -> round 2: the stored forecasts are what round 2 evaluates --------------------
def _round1_run(fake_tables):
    """A scripted round 1 on the fake bakery tables, with a fake Timestral."""
    from conftest import FAKE_AS_OF, make_fake_query
    from conftest import ScriptedLLM as Round1LLM
    from ration.agents.calcs import upcoming_events
    from ration.agents.data import BakeryData
    from ration.agents.round1 import run_round1
    from ration.agents.store import MemoryStore
    from ration.forecast.timestral import TimestralResult

    levels = tuple(sorted({i / 20 for i in range(1, 20)} | {0.01, 0.99}))

    def timestral(values, length, covariates):
        quantiles = [[100.0 * (s + 1) + 10 * lv for lv in levels] for s in range(length)]
        median = [q[levels.index(0.5)] for q in quantiles]
        return TimestralResult(quantile_levels=levels, median=median, quantiles=quantiles)

    requests = [
        ("article_units", "galettes", "g"),
        ("ingredient_kg", "butter", "b"),
        ("ingredient_price", "butter", "p"),
        ("bake_hours", "all", "h"),
        ("ingredient_price", "flour", "index"),
    ]
    plan = {
        "agent": "market",
        "events_considered": [e["event"] for e in upcoming_events(FAKE_AS_OF, 8)],
        "requests": [{"kind": k, "target": t, "reason": r} for k, t, r in requests],
        "metrics_chosen": [{"name": "m", "why": "w"}],
    }
    query = make_fake_query(fake_tables)
    store = MemoryStore()
    res = run_round1(
        FAKE_AS_OF,
        Round1LLM({"market": [[("series_catalog", {})], plan]}),
        BakeryData(FAKE_AS_OF, query=query),
        store,
        timestral,
        agents=["market"],
    )
    return res, store, query


def _bridge(fake_tables):
    from ration.agents.round2.round1_provider import (
        RealBakeryProvider,
        forecast_set_from_round1,
    )

    res, store, query = _round1_run(fake_tables)
    provider = RealBakeryProvider(res.as_of, query=query)
    fset = forecast_set_from_round1(
        provider, pd.DataFrame(store.forecasts), res.run_id, pd.DataFrame(store.requests)
    )
    return res, store, provider, fset


def test_round2_reads_the_forecasts_round1_stored(fake_tables):
    res, store, provider, fset = _bridge(fake_tables)
    assert fset.source == f"round1:{res.run_id}" and fset.horizon_weeks == 8
    assert set(fset.series) == {
        ("sales", "galettes"),
        ("usage", "butter"),
        ("price", "butter"),
        ("bake_hours", "all"),
    }
    assert "price:flour" in fset.errors  # an index is not a EUR price
    stored = [r for r in store.forecasts if r["series_key"] == "ingredient_kg:butter"]
    butter = fset.get("usage", "butter")
    assert butter.p("p50") == [round(r["p50"], 3) for r in stored]  # the very same numbers
    assert butter.points[0]["target_week"] == "2026-03-09"  # the decision week
    assert butter.issued_at == res.as_of and butter.model_size == "209M"
    # history served to the agents never goes past the decision instant
    view = VisibleData(provider, res.as_of)
    for kind in ("sales", "usage", "price"):
        assert (view.history(kind)["issued_at"] <= res.as_of).all()
    assert view.history("sales")["value"].max() < 1_000_000  # fake future rows are huge


def test_round2_runs_on_round1_forecasts_without_calling_timestral(fake_tables):
    res, _, provider, fset = _bridge(fake_tables)

    def forbidden(values, horizon, covariates):
        raise AssertionError("round 2 must not call Timestral when round 1 stored forecasts")

    plan = {
        "decision": "ACT",
        "summary": "Prepare easter.",
        "recommendations": [
            _rec("butter", 10.0, related_event="easter"),
            _rec("sugar", 10.0),  # never forecast in round 1: cannot be sized
            _rec("staff", 5000.0, kind="STAFFING", unit="h"),
        ],
        "rejected_alternatives": [{"option": "wait", "reason": "price"}],
    }
    llm = ScriptedLLM(full_script({"storage": "ACT", "staffing": "ACT"}, plan))
    result = run_round(provider, res.as_of, llm, forecaster=forbidden, forecasts=fset, trace=False)
    assert "round1:" in llm.tasks["Planner"] and "usage:butter" in llm.tasks["Planner"]
    kept = {r.item: r for r in result.plan.recommendations}
    assert "butter" in kept and "sugar" not in kept
    assert any("no usage forecast" in n for n in result.plan.guard_notes)
    # the staff gap comes from round 1's bake_hours forecast, and caps the extra hours
    staff = result.facts["staff"]
    first_week_hours = fset.get("bake_hours", "all").p("p50")[0]
    assert staff["weeks"][0]["hours_needed_p50"] == pytest.approx(first_week_hours, abs=0.1)
    if "staff" in kept:
        assert kept["staff"].quantity <= sum(w["gap_p90"] for w in staff["weeks"]) + 0.1
    assert result.to_dict()["forecasts"]["source"] == f"round1:{res.run_id}"
    assert result.provenance["stock"].startswith("FICTIONAL")
    assert result.provenance["sales"].startswith("SIMULATED")


def test_forecast_from_another_decision_week_or_from_the_future_is_refused(fake_tables):
    from ration.agents.round2.round1_provider import (
        RealBakeryProvider,
        forecast_set_from_round1,
    )

    res, store, query = _round1_run(fake_tables)
    rows = pd.DataFrame(store.forecasts)
    later = RealBakeryProvider(res.as_of + pd.Timedelta(weeks=2), query=query)
    stale = forecast_set_from_round1(later, rows, res.run_id)
    assert not stale.series and all("decision week" in e for e in stale.errors.values())

    earlier = RealBakeryProvider(res.as_of - pd.Timedelta(weeks=1), query=query)
    with pytest.raises(LeakageError):
        forecast_set_from_round1(earlier, rows, res.run_id)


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


def test_planner_timeout_is_retried_once_then_keeps_the_briefs(provider):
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
    result = run_round(provider, AS_OF, llm, forecaster=naive, trace=False)
    assert result.plan.decision == Decision.NO_ACTION and result.briefs
    assert "TimeoutError" in result.errors["planner"]
    assert "TimeoutError" in result.errors["planner_retry"]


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


# -- launching: a Timestral outage must not block round 2, and the reason must be readable --
def test_no_forecast_error_names_the_cause_once(provider):
    from ration.agents.round2.launch import failure_reason
    from ration.agents.round2.pipeline import NoForecastError

    def timestral_down(values, horizon, covariates):
        raise ValueError("no Timestral API reachable (https://timestral.example: HTTP 502)")

    with pytest.raises(NoForecastError) as caught:
        run_round(provider, AS_OF, ScriptedLLM({}), forecaster=timestral_down, trace=False)
    reason = failure_reason(caught.value)
    assert reason.count("no Timestral API reachable") == 1 and "HTTP 502" in reason
    assert "round 1" in reason and len(reason) <= 400
    assert len(caught.value.errors) > 5  # the per-series detail is kept on the exception


def test_launch_from_round1_never_calls_timestral(fake_tables, tmp_path, monkeypatch):
    from ration.agents.round2 import launch, round1_provider
    from ration.forecast import timestral

    res, _, provider, fset = _bridge(fake_tables)
    stored = lambda run_id, not_after=None: (provider, fset)  # noqa: E731
    monkeypatch.setattr(round1_provider, "load_round1", stored)

    def down(*args, **kwargs):
        raise AssertionError("Timestral must not be called on the round-1 path")

    monkeypatch.setattr(timestral, "forecast_series", down)
    monkeypatch.setattr(launch, "run_round", lambda *a, **kw: run_round(*a, trace=False, **kw))
    plan = {"decision": "NO_ACTION", "summary": "easter", "recommendations": []}
    result, path = launch.launch_from_round1(
        llm=ScriptedLLM(full_script({"storage": "WATCH"}, plan)), runs_dir=tmp_path
    )
    assert result.forecasts.source == f"round1:{res.run_id}" and path.exists()
