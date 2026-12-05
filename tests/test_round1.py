"""Round-1 orchestrator: merging, isolation of failures, anti-leakage. Offline (fakes only)."""

import pandas as pd
import pytest

from conftest import FAKE_AS_OF, ScriptedLLM, make_fake_query
from ration.agents.calcs import upcoming_events
from ration.agents.data import BakeryData
from ration.agents.round1 import run_round1
from ration.agents.series import build_series
from ration.agents.store import MemoryStore, latest_run, load_forecasts
from ration.forecast.timestral import TimestralResult

LEVELS = tuple(sorted({i / 20 for i in range(1, 20)} | {0.01, 0.99}))  # 21 levels


def fake_result(length: int) -> TimestralResult:
    quantiles = [[100.0 * (s + 1) + lv for lv in LEVELS] for s in range(length)]
    median = [q[LEVELS.index(0.5)] for q in quantiles]
    return TimestralResult(quantile_levels=LEVELS, median=median, quantiles=quantiles)


class Spy:
    def __init__(self):
        self.calls: list[tuple[list, int, list | None]] = []
        self.fail_on_call: set[int] = set()

    def __call__(self, values, length, covariates):
        self.calls.append((values, length, covariates))
        if len(self.calls) - 1 in self.fail_on_call:
            raise RuntimeError("timestral unreachable")
        return fake_result(length)


EVENTS = [e["event"] for e in upcoming_events(FAKE_AS_OF, 8)]


def plan(agent: str, requests: list[tuple[str, str, str]], events=None) -> dict:
    return {
        "agent": agent,
        "events_considered": EVENTS if events is None else events,
        "requests": [{"kind": k, "target": t, "reason": r} for k, t, r in requests],
        "metrics_chosen": [{"name": "m", "why": "w"}],
    }


def script(agent: str, requests) -> list:
    return [[("series_catalog", {})], plan(agent, requests)]


@pytest.fixture
def data(fake_bakery_data):
    return fake_bakery_data


def test_round1_end_to_end(as_of, data):
    llm = ScriptedLLM(
        {
            "market": script(
                "market",
                [
                    ("ingredient_kg", "butter", "butter need peaks"),
                    ("article_units", "galettes", "g"),
                ],
            ),
            "events": script("events", [("ingredient_kg", "butter", "galette week")]),
        }
    )
    spy, store = Spy(), MemoryStore()
    res = run_round1(as_of, llm, data, store, spy, agents=["market", "events"], run_id="r1")
    assert res.run_id == "r1"
    assert len(spy.calls) == 2  # one call per distinct series
    by_key = {r["series_key"]: r for r in res.requests}
    butter = by_key["ingredient_kg:butter"]
    assert butter["requested_by"] == ["market", "events"]
    assert any("butter need peaks" in r for r in butter["reasons"])
    assert any("galette week" in r for r in butter["reasons"])
    assert by_key["article_units:galettes"]["requested_by"] == ["market"]
    f = res.forecasts
    assert len(f) == 16 and len(store.forecasts) == 16
    assert (f["issued_at"] == as_of.to_pydatetime()).all()
    decision_week = pd.Timestamp("2026-03-09")
    expected = [(decision_week + pd.Timedelta(weeks=i)).date() for i in range(8)]
    assert list(f[f["series_key"] == "ingredient_kg:butter"]["target_week"]) == expected
    assert (f["p10"] < f["p50"]).all() and (f["p50"] < f["p90"]).all()
    assert set(f["model_size"]) == {"209M"}
    assert res.plans["market"].agent == "market"
    assert res.cost_usd is None or res.cost_usd >= 0
    assert len(store.agent_runs) == 2 and {r["status"] for r in store.agent_runs} == {"ok"}


def test_stale_series_skipped(as_of, data):
    llm = ScriptedLLM({"market": script("market", [("ingredient_price", "flour", "flour index")])})
    spy, store = Spy(), MemoryStore()
    res = run_round1(as_of, llm, data, store, spy, agents=["market"])
    assert spy.calls == []
    assert res.requests[0]["status"] == "skipped"
    assert "stale" in res.requests[0]["detail"]
    assert store.forecasts == []


def test_forecaster_failure_isolated(as_of, data):
    llm = ScriptedLLM(
        {
            "market": script(
                "market", [("ingredient_kg", "butter", "a"), ("article_units", "galettes", "b")]
            )
        }
    )
    spy, store = Spy(), MemoryStore()
    spy.fail_on_call = {0}
    res = run_round1(as_of, llm, data, store, spy, agents=["market"])
    status = {r["series_key"]: r["status"] for r in res.requests}
    assert status == {"ingredient_kg:butter": "failed", "article_units:galettes": "forecast"}
    assert "timestral unreachable" in res.requests[0]["detail"]
    assert len(res.forecasts) == 8


def test_agent_error_does_not_stop_round(as_of, data):
    llm = ScriptedLLM(
        {
            "market": [[("series_catalog", {})]] + ["not json"] * 10,
            "events": script("events", [("ingredient_kg", "butter", "ok")]),
        }
    )
    spy, store = Spy(), MemoryStore()
    res = run_round1(as_of, llm, data, store, spy, agents=["market", "events"])
    assert "market" in res.errors and "events" in res.plans
    assert [r["status"] for r in store.agent_runs] == ["error", "ok"]
    assert [r["status"] for r in res.requests] == ["forecast"]


def test_forecaster_receives_no_future_values(as_of, fake_tables):
    # The fake tables hold huge values after as_of: any leak shows up in the values sent.
    data = BakeryData(as_of, query=make_fake_query(fake_tables))
    llm = ScriptedLLM({"market": script("market", [("article_units", "galettes", "g")])})
    spy = Spy()
    run_round1(as_of, llm, data, MemoryStore(), spy, agents=["market"])
    values, length, covariates = spy.calls[0]
    assert max(v for v in values if v is not None) < 1_000_000
    s = build_series(data, "article_units", "galettes")
    assert s.last_known_week == pd.Timestamp("2026-03-02").date()
    assert length == 8 and len(covariates[0]) == len(values) + length
    assert values[-1] == s.values[-1]  # history ends at the last complete week before as_of


def test_lagging_series_forecasts_gap_but_stores_target_weeks(as_of, data):
    # Butter price: last observation lags; the call covers the gap, only the 8 target weeks stay.
    llm = ScriptedLLM({"market": script("market", [("ingredient_price", "butter", "p")])})
    spy, store = Spy(), MemoryStore()
    res = run_round1(as_of, llm, data, store, spy, agents=["market"])
    last = build_series(data, "ingredient_price", "butter").last_known_week
    gap = max(0, (pd.Timestamp("2026-03-09").date() - last).days // 7 - 1)
    assert spy.calls[0][1] == gap + 8
    assert len(res.forecasts) == 8
    assert res.forecasts["target_week"].iloc[0] == pd.Timestamp("2026-03-09").date()


def test_load_forecasts_roundtrip(as_of, data):
    llm = ScriptedLLM({"market": script("market", [("article_units", "galettes", "g")])})
    store = MemoryStore()
    res = run_round1(as_of, llm, data, store, Spy(), agents=["market"], run_id="abc")

    def query(sql, parameters=None):
        if "FROM forecasts" in sql:
            df = pd.DataFrame(store.forecasts)
            return df[df["run_id"] == parameters["run_id"]].reset_index(drop=True)
        df = pd.DataFrame(store.agent_runs)
        return df[df["as_of"] <= parameters["as_of"]][["run_id"]]

    loaded = load_forecasts("abc", query)
    assert len(loaded) == 8 and list(loaded["p50"]) == list(res.forecasts["p50"])
    assert latest_run(as_of, query) == "abc"
    assert latest_run(as_of - pd.Timedelta(days=1), query) is None


def test_build_failure_isolated(as_of, data, monkeypatch):
    from ration.agents import round1

    real = round1.build_series

    def flaky(d, kind, target, *a, **k):
        if target == "butter":
            raise RuntimeError("cannot build")
        return real(d, kind, target, *a, **k)

    monkeypatch.setattr(round1, "build_series", flaky)
    llm = ScriptedLLM(
        {
            "market": script(
                "market", [("ingredient_kg", "butter", "a"), ("article_units", "galettes", "b")]
            )
        }
    )
    store = MemoryStore()
    res = run_round1(as_of, llm, data, store, Spy(), agents=["market"])
    status = {r["series_key"]: r["status"] for r in res.requests}
    assert status == {"ingredient_kg:butter": "failed", "article_units:galettes": "forecast"}
    assert "cannot build" in res.requests[0]["detail"]
    assert len(store.agent_runs) == 1 and len(store.requests) == 2


def test_short_forecast_marked_failed(as_of, data):
    llm = ScriptedLLM({"market": script("market", [("article_units", "galettes", "g")])})

    def short(values, length, covariates):
        return fake_result(length - 1)

    res = run_round1(as_of, llm, data, MemoryStore(), short, agents=["market"])
    assert res.requests[0]["status"] == "failed"
    assert "steps" in res.requests[0]["detail"]
    assert res.forecasts.empty and "p50" in res.forecasts.columns


def test_store_keeps_null_cost(monkeypatch):
    from ration.agents import store as store_mod

    seen = {}
    monkeypatch.setattr(store_mod.db, "insert_df", lambda t, df: seen.update({t: df}) or len(df))
    monkeypatch.setattr(store_mod.db, "run_sql_file", lambda p: 0)
    store_mod.ClickHouseStore().write_agent_runs([{"cost_usd": 0.1}, {"cost_usd": None}])
    assert seen["agent_runs"]["cost_usd"].tolist() == [0.1, None]


class _BoomLLM:
    model = "boom"

    def complete(self, messages, tools=None, json_mode=False):
        raise RuntimeError("mistral 503")


def test_non_agent_error_is_recorded_and_round_continues(as_of, data):
    class Mixed:
        model = "mixed"

        def __init__(self):
            self.ok = ScriptedLLM({"events": script("events", [("ingredient_kg", "butter", "ok")])})

        def complete(self, messages, tools=None, json_mode=False):
            if "You are the market agent" in messages[0]["content"]:
                raise RuntimeError("mistral 503")
            return self.ok.complete(messages, tools, json_mode)

    store = MemoryStore()
    res = run_round1(as_of, Mixed(), data, store, Spy(), agents=["market", "events"])
    assert "RuntimeError: mistral 503" in res.errors["market"]
    assert "events" in res.plans
    assert [r["status"] for r in store.agent_runs] == ["error", "ok"]


def test_concurrent_lazy_loads_run_once(as_of, fake_query):
    import threading
    import time

    inside = 0
    max_inside = 0
    calls = []
    guard = threading.Lock()

    def query(sql, parameters=None):
        nonlocal inside, max_inside
        with guard:
            inside += 1
            max_inside = max(max_inside, inside)
            calls.append(sql)
        time.sleep(0.05)  # widen the race window
        try:
            return fake_query(sql, parameters)
        finally:
            with guard:
                inside -= 1

    d = BakeryData(as_of, query=query)
    threads = [
        threading.Thread(target=f)
        for f in (d._all_sales, d._all_sales, lambda: d._observations("butter")) * 2
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_inside == 1  # a shared session would raise on concurrent entry
    assert sum("sales_app_daily" in c for c in calls) == 1
    assert sum("butter_pricing" in c for c in calls) == 1


def test_plan_that_skips_an_upcoming_event_is_sent_back(as_of, data):
    assert EVENTS, "the fake decision instant must have events in its horizon"
    requests = [("article_units", "galettes", "g")]
    llm = ScriptedLLM(
        {
            "events": [
                [("series_catalog", {})],
                plan("events", requests, events=[]),
                plan("events", requests),
            ]
        }
    )
    res = run_round1(as_of, llm, data, MemoryStore(), Spy(), agents=["events"])
    assert "events" in res.plans
    correction = llm.calls[-1][-1]["content"]
    assert "events_considered" in correction and EVENTS[0] in correction


def test_failed_agent_keeps_its_usage_and_runs_are_written_last(as_of, data):
    order = []

    class OrderedStore(MemoryStore):
        def write_agent_runs(self, rows):
            order.append("agent_runs")
            super().write_agent_runs(rows)

        def write_forecasts(self, rows):
            order.append("forecasts")
            super().write_forecasts(rows)

    llm = ScriptedLLM(
        {
            "market": [[("series_catalog", {})]] + ["not json"] * 20,
            "events": script("events", [("ingredient_kg", "butter", "ok")]),
        }
    )
    store = OrderedStore()
    run_round1(as_of, llm, data, store, Spy(), agents=["market", "events"])
    failed = store.agent_runs[0]
    assert failed["status"] == "error"
    assert '"total": 0' not in failed["usage_json"] and failed["usage_json"] != "{}"
    assert order == ["forecasts", "agent_runs"]  # a run is visible only once its forecasts are


def test_crossed_or_non_finite_quantiles_never_reach_the_store(as_of, data):
    def crossed(values, length, covariates):
        res = fake_result(length)
        low = LEVELS.index(0.1)
        for step in res.quantiles:
            step[low] = step[LEVELS.index(0.5)] + 50  # p10 above p50
        return res

    llm = ScriptedLLM({"market": script("market", [("article_units", "galettes", "g")])})
    res = run_round1(as_of, llm, data, MemoryStore(), crossed, agents=["market"])
    assert (res.forecasts["p10"] <= res.forecasts["p50"]).all()

    def broken(values, length, covariates):
        res = fake_result(length)
        res.quantiles[-1][LEVELS.index(0.9)] = float("nan")
        return res

    llm = ScriptedLLM({"market": script("market", [("article_units", "galettes", "g")])})
    res = run_round1(as_of, llm, data, MemoryStore(), broken, agents=["market"])
    assert res.requests[0]["status"] == "failed" and res.forecasts.empty
