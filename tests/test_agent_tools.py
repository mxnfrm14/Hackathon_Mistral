import json
import math

import pytest

from ration.agents.runner import call_tool
from ration.agents.tools import ROUND1_TOOLS

EXPECTED = {
    "series_catalog",
    "sales_history",
    "ingredient_need",
    "bake_hours",
    "bake_hours_vs_roster",
    "price_history",
    "price_episodes",
    "carrying_cost",
    "days_of_cover",
    "event_uplift",
    "calendar",
}

CALLS = {
    "series_catalog": {},
    "sales_history": {"target": "viennoiseries"},
    "ingredient_need": {"ingredient": "butter"},
    "bake_hours": {},
    "bake_hours_vs_roster": {},
    "price_history": {"ingredient": "butter"},
    "price_episodes": {"ingredient": "butter"},
    "carrying_cost": {"ingredient": "butter", "kg": 20, "weeks_held": 3},
    "days_of_cover": {"ingredient": "butter"},
    "event_uplift": {"event": "galette_season", "target": "viennoiseries"},
    "calendar": {},
}


def _no_nan(obj):
    if isinstance(obj, float):
        assert not math.isnan(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _no_nan(v)
    elif isinstance(obj, list):
        for v in obj:
            _no_nan(v)


def test_registry_has_all_tools_with_object_schemas():
    assert set(ROUND1_TOOLS) == EXPECTED
    for name, tool in ROUND1_TOOLS.items():
        assert tool.name == name
        assert tool.parameters["type"] == "object"
        assert tool.schema()["function"]["name"] == name


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_every_tool_runs_and_is_json_serialisable(name, fake_bakery_data):
    out = call_tool(ROUND1_TOOLS, fake_bakery_data, name, CALLS[name])
    assert "error" not in out, out
    assert out["as_of"] == fake_bakery_data.as_of.isoformat()
    text = json.dumps(out, allow_nan=False)
    assert text
    _no_nan(out)


def test_notes_present(fake_bakery_data):
    d = fake_bakery_data
    assert "assumption_note" in call_tool(
        ROUND1_TOOLS, d, "ingredient_need", CALLS["ingredient_need"]
    )
    hours = call_tool(ROUND1_TOOLS, d, "bake_hours", {})
    assert "assumption_note" in hours and "bake_minutes_note" in hours
    cover = call_tool(ROUND1_TOOLS, d, "days_of_cover", {"ingredient": "butter"})
    assert "fictional_note" in cover and "assumption_note" in cover
    assert "fictional_note" in call_tool(ROUND1_TOOLS, d, "bake_hours_vs_roster", {})


def test_weeks_are_capped(fake_bakery_data):
    out = call_tool(
        ROUND1_TOOLS, fake_bakery_data, "sales_history", {"target": "viennoiseries", "weeks": 5000}
    )
    assert len(out["weeks"]) <= 156
    out = call_tool(
        ROUND1_TOOLS, fake_bakery_data, "sales_history", {"target": "viennoiseries", "weeks": 3}
    )
    assert len(out["weeks"]) == 3 == len(out["units"])
    assert "simulated_share" in out


def test_carrying_cost_uses_last_price_and_rejects_flour(fake_bakery_data):
    out = call_tool(ROUND1_TOOLS, fake_bakery_data, "carrying_cost", CALLS["carrying_cost"])
    assert out["price_unit"] == "EUR/kg"
    assert out["price_eur_per_kg"] > 0 and out["price_observed_on"]
    assert out["carrying_cost_eur"] > 0
    flour = call_tool(
        ROUND1_TOOLS,
        fake_bakery_data,
        "carrying_cost",
        {"ingredient": "flour", "kg": 10, "weeks_held": 2},
    )
    assert "error" in flour


def test_bad_arguments_become_errors(fake_bakery_data):
    d = fake_bakery_data
    assert "error" in call_tool(
        ROUND1_TOOLS, d, "event_uplift", {"event": "nope", "target": "viennoiseries"}
    )
    assert "error" in call_tool(ROUND1_TOOLS, d, "sales_history", {"target": "nope"})
    assert "error" in call_tool(ROUND1_TOOLS, d, "price_history", {"ingredient": "caviar"})
    assert "error" in call_tool(ROUND1_TOOLS, d, "days_of_cover", {"ingredient": "caviar"})
