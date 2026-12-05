"""The saving arithmetic the economics sub-agent quotes in the report.

Every number here is checked against a hand computation, because a saving is the
one figure a merchant will act on. The claims under test:

* a plan line is priced at the week it buys in, not the week it consumes;
* carrying cost is simple interest on the tied-up value, so buying at offset 0
  is free and buying at offset 4 is not;
* the three quantiles of a saving are not a rounding artefact — the P10 case can
  be the best case, and the P90 case the worst;
* nothing silently accepts a plan it cannot price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.forecast.savings import (
    ANNUAL_CARRYING_RATE,
    carrying_cost,
    expected_saving,
    plan_cost,
)

PRICE = "purchase_price_eur"


def _price_frame(p10: list[float], p50: list[float], p90: list[float]) -> pd.DataFrame:
    """A price forecast as the clients emit it, without the date bookkeeping."""
    return pd.DataFrame(
        {
            "product": "flour",
            "variable": PRICE,
            "target_week": pd.date_range("2024-01-01", periods=len(p50), freq="7D"),
            "p10": p10,
            "p50": p50,
            "p90": p90,
        }
    )


@pytest.fixture
def flat_frame() -> pd.DataFrame:
    """Eight weeks of a flat 2.00 EUR/kg price, all quantiles equal."""
    price = [2.00] * 8
    return _price_frame(price, price, price)


@pytest.fixture
def spread_frame() -> pd.DataFrame:
    """Eight weeks widening around 2.00: the P10 dips, the P90 rises."""
    p50 = [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7]
    p10 = [1.8, 1.9, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4]
    p90 = [2.2, 2.3, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0]
    return _price_frame(p10, p50, p90)


def test_a_line_is_priced_at_the_week_it_buys_in(flat_frame: pd.DataFrame) -> None:
    # 10 kg at offset 0 (2.00) plus 5 kg at offset 4 (2.00) = 30.00.
    assert plan_cost([(0, 10.0), (4, 5.0)], flat_frame) == pytest.approx(30.0)


def test_a_line_is_not_priced_at_the_spot_price(flat_frame: pd.DataFrame) -> None:
    """The merchant pays what the goods cost the week they are bought."""
    frame = _price_frame([3.0] * 8, [3.0] * 8, [3.0] * 8)
    assert plan_cost([(2, 10.0)], frame) == pytest.approx(30.0)
    assert plan_cost([(2, 10.0)], frame) != pytest.approx(10.0 * 2.00)


def test_plan_cost_uses_each_weeks_own_price(spread_frame: pd.DataFrame) -> None:
    # 2 kg at offset 1 (2.1) + 3 kg at offset 5 (2.5) = 4.2 + 7.5 = 11.7.
    assert plan_cost([(1, 2.0), (5, 3.0)], spread_frame) == pytest.approx(11.7)


def test_plan_cost_clamps_past_the_horizon(flat_frame: pd.DataFrame) -> None:
    """A plan reaching beyond the forecast is over-charged, not shortened."""
    far = plan_cost([(99, 4.0)], flat_frame)
    last = plan_cost([(7, 4.0)], flat_frame)
    assert far == pytest.approx(last)


def test_an_empty_plan_costs_nothing(flat_frame: pd.DataFrame) -> None:
    assert plan_cost([], flat_frame) == 0.0
    assert carrying_cost([], flat_frame) == 0.0
    assert expected_saving([], flat_frame, [2.0] * 8) == (0.0, 0.0, 0.0)


def test_negative_kilograms_are_refused(flat_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="negative"):
        plan_cost([(0, -1.0)], flat_frame)
    with pytest.raises(ValueError, match="negative"):
        carrying_cost([(0, -1.0)], flat_frame)
    with pytest.raises(ValueError, match="negative"):
        expected_saving([(0, -1.0)], flat_frame, [2.0] * 8)


def test_carrying_cost_is_simple_interest_on_the_tied_up_value(
    flat_frame: pd.DataFrame,
) -> None:
    # r * (10 * 2.0 * 0 + 5 * 2.0 * 4) / 52 = 0.08 * 40 / 52.
    expected = ANNUAL_CARRYING_RATE * (5.0 * 2.0 * 4) / 52.0
    assert carrying_cost([(0, 10.0), (4, 5.0)], flat_frame) == pytest.approx(expected)


def test_buying_for_this_week_carries_nothing(flat_frame: pd.DataFrame) -> None:
    assert carrying_cost([(0, 100.0)], flat_frame) == 0.0


def test_carrying_cost_grows_with_the_holding_period(flat_frame: pd.DataFrame) -> None:
    near = carrying_cost([(1, 10.0)], flat_frame)
    far = carrying_cost([(6, 10.0)], flat_frame)
    assert near < far


def test_a_zero_rate_removes_carrying_cost(flat_frame: pd.DataFrame) -> None:
    assert carrying_cost([(6, 10.0)], flat_frame, annual_rate=0.0) == 0.0


def test_a_negative_rate_is_refused(flat_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="annual_rate"):
        carrying_cost([(1, 10.0)], flat_frame, annual_rate=-0.01)


def test_doubling_the_volume_doubles_the_carrying_cost(
    spread_frame: pd.DataFrame,
) -> None:
    single = carrying_cost([(4, 10.0)], spread_frame)
    double = carrying_cost([(4, 20.0)], spread_frame)
    assert double == pytest.approx(2.0 * single)


def test_expected_saving_reports_one_number_per_quantile(
    spread_frame: pd.DataFrame,
) -> None:
    plan = [(0, 10.0), (4, 5.0)]
    spot = [2.2] * 8

    p10, p50, p90 = expected_saving(plan, spread_frame, spot)
    carry = carrying_cost(plan, spread_frame)

    # Gross at each quantile, minus the same carrying cost in all three cases.
    gross_p10 = 10.0 * (2.2 - 1.8) + 5.0 * (2.2 - 2.1)
    gross_p50 = 10.0 * (2.2 - 2.0) + 5.0 * (2.2 - 2.4)
    gross_p90 = 10.0 * (2.2 - 2.2) + 5.0 * (2.2 - 2.7)
    assert p10 == pytest.approx(gross_p10 - carry)
    assert p50 == pytest.approx(gross_p50 - carry)
    assert p90 == pytest.approx(gross_p90 - carry)


def test_saving_is_net_of_carrying_cost(flat_frame: pd.DataFrame) -> None:
    """Buying at spot saves nothing in gross terms, so the saving is the carry."""
    plan = [(4, 10.0)]
    spot = [2.0] * 8  # equal to every P50, so gross saving is zero

    carry = carrying_cost(plan, flat_frame)
    assert carry > 0.0
    p10, p50, p90 = expected_saving(plan, flat_frame, spot)
    assert p50 == pytest.approx(-carry)
    assert p10 == pytest.approx(-carry)
    assert p90 == pytest.approx(-carry)


def test_buying_above_spot_loses_money(spread_frame: pd.DataFrame) -> None:
    """A plan priced above the spot path saves a negative amount."""
    plan = [(5, 10.0)]  # 2.5 at offset 5
    spot = [2.0] * 8  # while spot stays at 2.0 everywhere
    p10, p50, p90 = expected_saving(plan, spread_frame, spot)
    assert p50 < 0.0
    assert p10 > p50
    assert p90 < p50


def test_a_flat_frame_gives_the_same_saving_at_every_quantile(
    flat_frame: pd.DataFrame,
) -> None:
    plan = [(0, 10.0), (3, 4.0)]
    p10, p50, p90 = expected_saving(plan, flat_frame, [2.0] * 8)
    assert p10 == pytest.approx(p50)
    assert p50 == pytest.approx(p90)


def test_mixed_variables_are_refused(spread_frame: pd.DataFrame) -> None:
    mixed = pd.concat(
        [spread_frame, spread_frame.assign(variable="demand_kg")], ignore_index=True
    )
    with pytest.raises(ValueError, match="mix variables"):
        plan_cost([(0, 1.0)], mixed)


def test_a_frame_without_p50_is_refused(spread_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="p50"):
        plan_cost([(0, 1.0)], spread_frame.drop(columns=["p50"]))


def test_a_missing_quantile_is_refused(spread_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="p90"):
        expected_saving([(0, 1.0)], spread_frame.drop(columns=["p90"]), [2.2] * 8)


def test_an_empty_forecast_is_refused() -> None:
    empty = _price_frame([], [], [])
    with pytest.raises(ValueError, match="empty forecast"):
        plan_cost([(0, 1.0)], empty)


def test_a_negative_week_offset_is_refused(flat_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="week offset"):
        plan_cost([(-1, 1.0)], flat_frame)


def test_savings_are_reproducible(spread_frame: pd.DataFrame) -> None:
    """The same inputs give the same figure, so a quoted saving can be checked."""
    plan = [(0, 7.0), (2, 3.5)]
    spot = [2.15] * 8
    first = expected_saving(plan, spread_frame, spot)
    second = expected_saving(plan, spread_frame, spot)
    assert first == second
    assert plan_cost(plan, spread_frame) == plan_cost(plan, spread_frame)


def test_a_short_spot_series_is_clamped(spread_frame: pd.DataFrame) -> None:
    """A spot path shorter than the plan is extended with its last value."""
    plan = [(5, 2.0)]
    short = expected_saving(plan, spread_frame, [2.2])
    long = expected_saving(plan, spread_frame, [2.2] * 8)
    assert short == pytest.approx(long)


def test_spot_prices_accept_a_series_and_a_list(spread_frame: pd.DataFrame) -> None:
    plan = [(0, 3.0)]
    as_list = expected_saving(plan, spread_frame, [2.2] * 8)
    as_series = expected_saving(plan, spread_frame, pd.Series([2.2] * 8))
    as_array = expected_saving(plan, spread_frame, np.full(8, 2.2))
    assert as_list == pytest.approx(as_series)
    assert as_list == pytest.approx(as_array)
