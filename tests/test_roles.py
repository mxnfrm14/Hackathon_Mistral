import pytest
from pydantic import ValidationError

from ration.agents.roles import ROUND1_RULES, ROUND1_SPECS
from ration.agents.schemas import ForecastPlan, ForecastRequest
from ration.agents.tools import ROUND1_TOOLS


def test_six_specs():
    assert set(ROUND1_SPECS) == {
        "yield_finance",
        "market",
        "quality",
        "storage",
        "staffing",
        "events",
    }


@pytest.mark.parametrize("name", list(ROUND1_SPECS))
def test_spec_wiring(name):
    spec = ROUND1_SPECS[name]
    assert set(spec.tools) <= set(ROUND1_TOOLS)
    assert {"series_catalog", "calendar"} <= set(spec.tools)
    assert spec.system_prompt.startswith(f"You are the {name} agent of RATION")
    assert ROUND1_RULES in spec.system_prompt
    assert spec.output_model is ForecastPlan


def test_events_agent_uses_event_tools():
    assert {"event_uplift", "sales_history"} <= set(ROUND1_SPECS["events"].tools)


def test_unknown_target_rejected():
    with pytest.raises(ValidationError):
        ForecastRequest(kind="ingredient_kg", target="unobtainium", reason="x")


def _plan(requests):
    return {
        "agent": "market",
        "requests": requests,
        "metrics_chosen": [{"name": "price trend", "why": "cost"}],
    }


def test_valid_plan_parses():
    plan = ForecastPlan.model_validate(
        _plan([{"kind": "article_units", "target": "galettes", "reason": "peak"}])
    )
    assert plan.requests[0].target == "galettes"


def test_plan_without_requests_fails():
    with pytest.raises(ValidationError):
        ForecastPlan.model_validate(_plan([]))
