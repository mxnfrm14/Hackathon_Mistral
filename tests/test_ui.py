"""Dashboard: it reads the rounds the backend wrote, checks the edited plan, logs decisions.

The round under test is produced by the real pipeline on the real-data provider (offline
tables, scripted LLM), so a change of the backend JSON breaks these tests, not the screen.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ration.agents.round2.bakery_provider import BakeryProvider
from ration.agents.round2.pipeline import run_round
from ration.agents.round2.store import save_json
from ration.ui.charts import forecast_chart, staff_chart, week_label
from ration.ui.checks import PlanLine, check_plan
from ration.ui.contract import RoundRun
from ration.ui.decisions import record_decision
from ration.ui.sources import load_runs
from test_agents_round import ScriptedLLM, _rec, full_script, naive

APP = Path(__file__).resolve().parents[1] / "src" / "ration" / "ui" / "app.py"
RECS = [
    _rec("butter", 60.0, related_event="galette_season", estimated_cost_eur=300.0),
    _rec("flour", 400.0, estimated_cost_eur=None),
    _rec("staff", 12.0, kind="STAFFING", unit="hours", estimated_cost_eur=192.0),
]


class ShortStaffed(BakeryProvider):
    """The real-data provider with a 30 h week, so the fake bakehouse has an hours gap and the
    staffing line survives the guards (which drop extra hours when there is no gap)."""

    def staff(self, as_of):
        snap = super().staff(as_of)
        snap.values["weekly_production_hours"] = 30.0
        return snap


def write_round(directory: Path, as_of, query, run_id="r1", recs=RECS, decision="ACT") -> Path:
    plan = {
        "decision": decision,
        "summary": "Prepare galette_season and christmas.",
        "recommendations": list(recs),
        "rejected_alternatives": [{"option": "wait", "reason": "price"}],
    }
    llm = ScriptedLLM(full_script({"storage": "ACT", "staffing": "WATCH"}, plan))
    result = run_round(
        ShortStaffed(as_of, query=query), as_of, llm, forecaster=naive, trace=False, run_id=run_id
    )
    return save_json(result, directory)


@pytest.fixture
def runs_dir(tmp_path, as_of, fake_query) -> Path:
    write_round(tmp_path, as_of, fake_query)
    return tmp_path


@pytest.fixture
def run(runs_dir) -> RoundRun:
    return load_runs(runs_dir).runs["r1"]


# -- source ---------------------------------------------------------------------------------
def test_reads_the_round_the_backend_wrote(run, as_of):
    assert run.as_of == as_of.isoformat() and run.run_date == "2026-03-11"
    assert run.plan.decision == "ACT" and run.plan.status == "PENDING_HUMAN"
    assert set(run.briefs) == {"yield_finance", "quality", "market", "storage", "staffing"}
    assert run.events_note is not None and run.events_note.events
    assert [r.item for r in run.plan.recommendations] == ["butter", "flour", "staff"]
    assert run.label("butter") == "Butter" and run.label("galettes") == "Galettes des rois"
    assert run.unit("price", "butter") == "€/kg" and run.unit("sales", "galettes") == "units/week"
    assert run.series("price", "flour") is None  # no flour price in the real data
    assert {"stock", "usage", "finance"} <= set(run.not_real()) and "price" not in run.not_real()


def test_forecasts_are_issued_at_the_decision_instant(run):
    for s in run.forecasts.series:
        assert s.issued_at == run.as_of
        assert s.actuals and len(s.forecast) == run.forecasts.horizon_weeks
        assert all(a.week_start < s.forecast[0].target_week for a in s.actuals)  # no overlap
        assert all(p.p10 <= p.p50 <= p.p90 for p in s.forecast)


def test_no_fixture_fallback_when_nothing_was_run(tmp_path):
    loaded = load_runs(tmp_path)
    assert loaded.runs == {} and loaded.notices == []
    assert load_runs(tmp_path / "missing").runs == {}


def test_newest_decision_first_and_bad_files_are_reported(runs_dir, as_of, fake_query):
    import pandas as pd

    write_round(runs_dir, as_of - pd.Timedelta(weeks=1), fake_query, run_id="older")
    (runs_dir / "junk.json").write_text("{not json")
    (runs_dir / "other.json").write_text(json.dumps({"final": {}}))
    loaded = load_runs(runs_dir)
    assert list(loaded.runs) == ["r1", "older"]
    assert sorted(loaded.notices) == [
        "Unreadable run skipped: junk.json",
        "Unreadable run skipped: other.json",
    ]


# -- charts: solid = measured, dashed = forecast ---------------------------------------------
def test_measured_is_solid_and_forecast_is_dashed(run):
    series = run.series("sales", "baguettes")
    fig = forecast_chart(series, "units/week", run.catalog.events_in_horizon)
    by_name = {t.name: t for t in fig.data if t.name}
    assert by_name["Measured"].line.dash is None  # solid
    assert by_name["Forecast (Timestral, P50)"].line.dash == "dash"
    assert len(by_name["Measured"].x) == 26
    # The dashed line starts on the last measured point and never goes back in time.
    assert by_name["Forecast (Timestral, P50)"].x[0] == by_name["Measured"].x[-1]
    assert week_label(series, 1).startswith("W1 · ")


def test_staff_chart_plots_the_facts_sheet(run):
    weeks = run.facts["staff"]["weeks"]
    fig = staff_chart(weeks)
    assert len(fig.data[0].y) == len(weeks) == 8
    assert fig.data[1].line.dash == "dash"  # hours needed come from the forecast


# -- checks on the edited plan ---------------------------------------------------------------
def lines_of(run, **overrides) -> list[PlanLine]:
    return [PlanLine(r, **overrides.get(r.item, {})) for r in run.plan.recommendations]


def test_recommended_plan_totals(run):
    check = check_plan(run, lines_of(run))
    assert check.ok
    assert check.total_cost_eur == pytest.approx(492.0)
    assert check.uncosted == 1  # flour has no price
    assert check.purchases_kg_by_zone == {"cold": 60.0, "dry": 400.0}
    assert check.staff_hours == 12.0


def test_buying_more_than_the_free_storage_warns(run):
    free = run.facts["zones"]["cold"]["free_kg"]
    check = check_plan(run, lines_of(run, butter={"quantity": free + 10}))
    assert any("Cold storage" in w for w in check.warnings)
    assert check_plan(run, lines_of(run, butter={"kept": False})).ok  # dropping the line clears it


def test_cost_scales_with_the_quantity_and_cash_is_checked(run):
    lines = lines_of(run, butter={"quantity": 120.0})
    assert lines[0].modified and lines[0].cost_eur == pytest.approx(600.0)
    cash = run.facts["finance"]["cash_available_eur"]
    big = lines_of(run, butter={"quantity": 60.0 * (cash / 300.0) * 2})
    assert any("cash available" in w for w in check_plan(run, big).warnings)


# -- decision log ----------------------------------------------------------------------------
def test_record_decision_appends_jsonl(run, tmp_path):
    path = tmp_path / "out" / "decisions.jsonl"
    lines = lines_of(run, flour={"kept": False}, butter={"quantity": 40.0})
    for status in ("APPROVED", "REJECTED"):
        record_decision(
            run=run,
            lines=lines,
            status=status,
            approved_by="Test",
            note="n",
            warnings=["w"],
            path=path,
        )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["status"] for r in rows] == ["APPROVED", "REJECTED"]
    first = rows[0]
    assert first["run_id"] == "r1" and first["modified"] and first["approved_by"] == "Test"
    by_item = {ln["item"]: ln for ln in first["lines"]}
    assert by_item["butter"]["quantity"] == 40.0 and by_item["butter"]["recommended_quantity"] == 60
    assert by_item["flour"]["kept"] is False and by_item["flour"]["quantity"] == 0.0
    assert "stock" in first["data_not_real"]


# -- the page itself -------------------------------------------------------------------------
def app_test(directory: Path, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RATION_RUNS_DIR", str(directory))
    monkeypatch.setenv("RATION_DECISIONS_PATH", str(tmp_path / "decisions.jsonl"))
    return AppTest.from_file(str(APP), default_timeout=30).run()


def page_text(at) -> str:
    return " ".join(str(m.value) for m in at.markdown)


def test_page_renders_a_round_and_logs_the_approval(runs_dir, monkeypatch, tmp_path):
    at = app_test(runs_dir, monkeypatch, tmp_path)
    assert not at.exception and not at.error
    text = page_text(at)
    assert "Act now" in text and "The five audits" in text and "Galette season" in text
    assert "fictional" in text  # the stock is labelled
    at.button(key="r1_approve").click().run()
    assert not at.exception and not at.error
    row = json.loads((tmp_path / "decisions.jsonl").read_text().splitlines()[0])
    assert row["status"] == "APPROVED" and row["modified"] is False and len(row["lines"]) == 3


def test_page_with_no_round_says_so(tmp_path, monkeypatch):
    at = app_test(tmp_path / "empty", monkeypatch, tmp_path)
    assert not at.exception and not at.error
    assert "No round yet." in page_text(at)


def test_page_shows_calm_when_the_plan_is_no_action(tmp_path, as_of, fake_query, monkeypatch):
    write_round(tmp_path, as_of, fake_query, run_id="calm", recs=[], decision="NO_ACTION")
    at = app_test(tmp_path, monkeypatch, tmp_path)
    assert not at.exception and not at.error
    assert "The signal is calm" in page_text(at)
    assert not [b for b in at.button if b.key == "calm_approve"]


def test_a_round_run_on_round1_forecasts_is_readable():
    """Such a round carries a `bake_hours` series: the dashboard must load it, not skip it."""
    from ration.ui.contract import Series

    series = Series.model_validate(
        {
            "kind": "bake_hours",
            "item": "all",
            "issued_at": "2026-12-07T06:00:00+00:00",
            "model": "timestral",
            "model_size": "209M",
            "last_actual_week": "2026-11-23",
            "actuals": [{"week_start": "2026-11-23", "value": 120.0}],
            "forecast": [
                {"week": 1, "target_week": "2026-12-07", "p10": 100.0, "p50": 130.0, "p90": 160.0}
            ],
        }
    )
    assert series.kind == "bake_hours"
    assert forecast_chart(series, unit="hours/week", events=[]).data


def test_new_round_button_shows_the_new_round_or_the_reason_it_failed(
    tmp_path, as_of, fake_query, monkeypatch
):
    from types import SimpleNamespace

    from ration.agents.round2 import launch
    from ration.agents.round2.pipeline import NoForecastError

    write_round(tmp_path, as_of, fake_query, run_id="first", recs=[], decision="NO_ACTION")
    calls = []

    def from_round1(**kwargs):
        calls.append("round1")
        write_round(tmp_path, as_of, fake_query, run_id="second", recs=[], decision="NO_ACTION")
        return SimpleNamespace(run_id="second"), None

    def live(*args, **kwargs):
        calls.append("live")
        raise NoForecastError({"sales:x": "no Timestral API reachable (HTTP 502)"})

    monkeypatch.setattr(launch, "launch_from_round1", from_round1)
    monkeypatch.setattr(launch, "launch_round", live)
    at = app_test(tmp_path, monkeypatch, tmp_path)

    # default: the forecasts round 1 stored, Timestral not called; the new round is selected
    at.button(key="launch").click().run()
    assert calls == ["round1"]
    assert not at.exception and not at.error
    assert at.session_state["run_id"] == "second"

    # forecasting live while Timestral is down: the screen says why, in one line
    next(c for c in at.checkbox if "Forecast again" in c.label).check().run()
    at.button(key="launch").click().run()
    assert calls == ["round1", "live"]
    assert len(at.error) == 1 and "no Timestral API reachable (HTTP 502)" in at.error[0].value
