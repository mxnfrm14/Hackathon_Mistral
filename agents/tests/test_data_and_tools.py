from datetime import date

import pytest

from ration.agents.shared.data import SyntheticDataProvider
from ration.agents.shared.tools import TOOLS, call_tool

from .conftest import AS_OF


def test_history_never_reaches_decision_week(dp):
    for product in dp.products():
        rows = dp.price_history(product, "metro", 500)
        assert max(date.fromisoformat(r["week_start"]) for r in rows) < AS_OF
        assert all(r["is_synthetic"] == 1 for r in rows)


def test_forecast_ignores_future_data():
    """Corrupting every week from the decision week on must not change the forecast."""
    clean = SyntheticDataProvider(AS_OF)
    poisoned = SyntheticDataProvider(AS_OF)
    for product in clean.products():
        for row in poisoned._full_series(product):
            if row["week_start"] >= AS_OF:
                row.update(price_metro=1e6, price_rungis=1e6, demand_kg=1e6)
        for var in ("purchase_price_eur", "demand_kg"):
            assert clean.forecast(product, var) == poisoned.forecast(product, var)


def test_forecast_quantiles_ordered(dp):
    for product in dp.products():
        fc = dp.forecast(product, "purchase_price_eur")
        assert len(fc) == 8
        assert all(r["p10"] <= r["p50"] <= r["p90"] for r in fc)


def test_calendar_knows_french_events():
    names = {
        e["name"] for w in SyntheticDataProvider(date(2027, 1, 4)).calendar(8) for e in w["events"]
    }
    assert any("Epiphanie" in n for n in names)
    assert any("Chandeleur" in n for n in names)


MINIMAL_ARGS = {
    "get_forecast": {"variable": "demand_kg"},
    "estimate_saving": {"kg": 50, "buy_week": 0, "consume_week": 2},
}


@pytest.mark.parametrize("name", sorted(TOOLS))
def test_every_tool_runs_for_every_product(dp, name):
    tool = TOOLS[name]
    assert tool.schema()["function"]["name"] == name
    takes_product = "product" in tool.parameters["properties"]
    for product in dp.products() if takes_product else [None]:
        args = dict(MINIMAL_ARGS.get(name, {}))
        if takes_product:
            args["product"] = product
        out = call_tool(dp, name, args)
        assert "error" not in out, out


def test_tool_errors_are_returned_not_raised(dp):
    assert "error" in call_tool(dp, "get_stock_state", {"product": "caviar"})
    assert "error" in call_tool(
        dp, "estimate_saving", {"product": "poultry", "kg": 1, "buy_week": 5, "consume_week": 1}
    )
    assert "error" in call_tool(dp, "place_order", {})


def test_signal_validity_flags_unreliable_signal():
    # strawberries: announced events do not lift prices in this data -> not STRONG
    dp = SyntheticDataProvider(date(2027, 5, 3))
    assert call_tool(dp, "get_signal_validity", {"product": "strawberries"})["verdict"] != "STRONG"
    assert call_tool(dp, "get_signal_validity", {"product": "poultry"})["verdict"] == "STRONG"


def test_staff_gap_around_christmas(dp):
    weeks = call_tool(dp, "estimate_staff_need", {})["weeks"]
    assert any(w["gap_hours_p90"] > 0 for w in weeks[:4])
    assert all(w["available_hours"] >= 0 for w in weeks)


def test_saving_flags_shelf_life(dp):
    out = call_tool(
        dp, "estimate_saving", {"product": "poultry", "kg": 100, "buy_week": 0, "consume_week": 3}
    )
    assert out["exceeds_shelf_life"] is True
    assert out["net_saving_p50_eur"] == pytest.approx(
        out["gross_saving_p50_eur"] - out["carrying_cost_eur"], abs=0.02
    )
