"""Demo UI: fixtures honour the contract, client-side validators, data sources."""

from __future__ import annotations

import json

import pytest

from ration.ui.build_fixtures import build
from ration.ui.contract import DemoRun, ProductParams
from ration.ui.decisions import record_decision
from ration.ui.sources import adapt_pipeline_result, load_backend, load_fixtures
from ration.ui.validators import check_plan, project_stock


@pytest.fixture(scope="module")
def runs() -> dict[str, DemoRun]:
    return load_fixtures().runs


def plan_of(run: DemoRun) -> dict[int, float]:
    return {wp.week: wp.kg for wp in run.plan()}


def failing(run: DemoRun, plan: dict[int, float]) -> set[str]:
    return {r.name for r in check_plan(run, plan).results if not r.passed}


def test_committed_fixture_is_up_to_date():
    from ration.ui.build_fixtures import FIXTURE_PATH

    assert json.loads(FIXTURE_PATH.read_text(encoding="utf-8")) == json.loads(
        json.dumps(build(), ensure_ascii=False)
    ), "run `make ui-fixtures` and commit the result"


def test_three_scenarios_tell_the_story(runs):
    assert list(runs) == ["fete", "refus", "silence"]
    assert runs["fete"].conclusion.decision == "STAGGER"
    assert runs["refus"].conclusion.decision == "ESCALATE"
    assert any(b.verdict == "BLOCKED" and b.agent == "quality" for b in runs["refus"].briefs)
    silence = runs["silence"]
    assert silence.conclusion.decision == "NO_ACTION"
    assert {b.verdict for b in silence.briefs} == {"CALM"}
    assert not silence.conclusion.orders
    for run in runs.values():
        assert run.is_synthetic
        assert len(run.briefs) == 4
        assert len(run.forecast("purchase_price_eur")) == 12
        assert len(run.forecast("demand_kg")) == 12
        assert all(f.issued_at and f.issued_at[:10] <= run.run_date for f in run.forecasts)
        assert all(f.p10 <= f.p50 <= f.p90 for f in run.forecasts)


def test_fete_peak_is_in_the_holiday_weeks(runs):
    price = runs["fete"].forecast("purchase_price_eur")
    peak = max(range(len(price)), key=lambda w: price[w].p50)
    assert peak == 3


def test_recommended_plans_pass_every_validator(runs):
    for run in runs.values():
        assert check_plan(run, plan_of(run)).passed, run.scenario


def test_one_notch_up_in_week_3_trips_the_capacity_guard(runs):
    run = runs["fete"]
    plan = plan_of(run)
    plan[3] += 10
    assert failing(run, plan) == {"storage_cap"}


def test_shelf_life_gate_catches_early_buying(runs):
    run = runs["fete"]
    plan = plan_of(run)
    plan[0] += 300  # bought in week 0, poultry keeps 10 days
    plan[3] -= 100
    assert "shelf_life_gate" in failing(run, plan)


def test_size_cap_and_price_sanity(runs):
    run = runs["fete"]
    plan = plan_of(run)
    plan[6] = 400  # far above the P90 need of a quiet week
    assert "size_cap" in failing(run, plan)

    bad = run.model_copy(deep=True)
    bad.conclusion.orders[0].weeks_plan[1].expected_price_eur = 99.0
    assert "price_sanity" in failing(bad, plan_of(bad))


def test_stock_projection_is_fefo_and_counts_waste():
    params = ProductParams(product="x", label="X", shelf_life_days=7, capacity_kg=100)
    proj = project_stock(params, {0: 70}, [35, 35])
    assert proj.peak_kg[0] == 70
    assert proj.waste_kg == [0, 35]  # the second half expires on day 7, unsold
    assert proj.expired_batches == [(0, 35.0)]


def test_missing_product_params_blocks_approval(runs):
    run = runs["fete"].model_copy(update={"product_params": None})
    assert not check_plan(run, plan_of(run)).passed


def test_backend_falls_back_to_fixtures_when_empty(tmp_path):
    loaded = load_backend(tmp_path)
    assert loaded.source == "fixtures"
    assert loaded.notices


def test_backend_reads_pipeline_result_shape(tmp_path, runs):
    fete = runs["fete"]
    raw = {
        "product": "poultry",
        "as_of": "2026-12-07",
        "is_synthetic": True,
        "briefs": {b.agent: b.model_dump() | {"notes": []} for b in fete.briefs},
        "draft": {},
        "challenge": {
            "stance": "CHALLENGE",
            "objections": [{"claim": "too early", "counter_argument": "shelf life"}],
        },
        "final": fete.conclusion.model_dump() | {"agent": "planner", "product": "poultry"},
        "trace_ids": {"yield": "abc", "market": None},
        "cost_eur": 0.05,
    }
    (tmp_path / "poultry.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    loaded = load_backend(tmp_path)
    assert loaded.source == "backend"
    assert any("broken.json" in n for n in loaded.notices)
    run = loaded.runs["poultry"]
    assert run.run_cost_eur == 0.05
    assert run.langfuse_trace_ids == {"yield": "abc"}
    assert run.challenge and run.challenge.stance == "CHALLENGE"
    assert run.conclusion.decision == "STAGGER"
    assert adapt_pipeline_result(raw).forecasts == []


def test_record_decision_appends_jsonl(tmp_path):
    path = tmp_path / "d" / "decisions.jsonl"
    for status in ("APPROVED", "REJECTED"):
        record_decision(
            scenario="fete",
            product="poultry",
            run_date="2026-12-01",
            recommended_decision="STAGGER",
            status=status,
            approved_by="Erwan",
            note="ok",
            modified=False,
            plan={0: 120.0},
            validators={"storage_cap": True},
            source="fixtures",
            path=path,
        )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["APPROVED", "REJECTED"]
    assert rows[0]["approved_by"] == "Erwan"
