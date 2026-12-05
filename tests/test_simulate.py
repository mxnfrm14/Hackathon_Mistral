"""The stock simulator: FIFO, expiry, capacity and the window accounting."""

from __future__ import annotations

import pandas as pd
import pytest

from ration.backtest.simulate import StockSimulator, simulate_plan
from ration.config import CONSUMPTION_LAG_WEEKS


def _truth(rows: list[tuple[float, float]], product: str = "test") -> pd.DataFrame:
    """A minimal realised frame: (price, demand) per week, oldest first."""
    return pd.DataFrame(
        {
            "product": product,
            "week_start": [f"2023-01-{day:02d}" for day in range(2, 2 + len(rows))],
            "price_eur": [price for price, _ in rows],
            "demand_kg": [demand for _, demand in rows],
        }
    )


def test_a_purchase_arrives_after_the_lag() -> None:
    sim = StockSimulator("p", capacity_kg=100.0, shelf_life_days=28, lag_weeks=1)
    sim.register_purchase(week=0, kg=10.0, price_eur=2.0)

    assert sim.begin_week(0) == 0.0, "ordered in week 0, arrives in week 1"
    assert sim.begin_week(1) == pytest.approx(10.0)
    assert sim.current_stock() == pytest.approx(10.0)


def test_cost_is_charged_at_the_purchase_week() -> None:
    sim = StockSimulator("p", capacity_kg=100.0, shelf_life_days=28, lag_weeks=1)
    sim.register_purchase(week=0, kg=10.0, price_eur=2.5)
    result = sim.result()
    assert result.cost_eur == pytest.approx(25.0)
    assert result.kg_purchased == pytest.approx(10.0)


def test_consumption_is_fifo() -> None:
    """The oldest lot is consumed first, so a later lot survives untouched."""
    sim = StockSimulator("p", capacity_kg=100.0, shelf_life_days=365, lag_weeks=0)
    sim.register_purchase(week=0, kg=5.0, price_eur=1.0)
    sim.register_purchase(week=1, kg=5.0, price_eur=1.0)

    sim.begin_week(0)
    sim.finish_week(0, demand_kg=1.0)
    sim.begin_week(1)
    sim.finish_week(1, demand_kg=4.0)

    assert sim.current_stock() == pytest.approx(5.0)
    sim.begin_week(2)
    outcome = sim.finish_week(2, demand_kg=5.0)
    assert outcome.sold_kg == pytest.approx(5.0)
    assert sim.current_stock() == pytest.approx(0.0)


def test_strawberries_keep_nothing_for_next_week() -> None:
    """Four days of shelf life is zero whole weeks: a lot lives one week only."""
    sim = StockSimulator(
        "strawberries", capacity_kg=100.0, shelf_life_days=4, lag_weeks=0
    )
    assert sim.shelf_weeks == 0

    sim.register_purchase(week=0, kg=10.0, price_eur=1.0)
    sim.begin_week(0)
    first = sim.finish_week(0, demand_kg=0.0)
    assert first.wasted_kg == 0.0, "not expired during its own week"

    sim.begin_week(1)
    second = sim.finish_week(1, demand_kg=5.0)
    assert second.wasted_kg == pytest.approx(10.0)
    assert second.sold_kg == 0.0
    assert second.stockout_kg == pytest.approx(5.0)


def test_leeks_carry_exactly_one_week() -> None:
    sim = StockSimulator("leeks", capacity_kg=100.0, shelf_life_days=10, lag_weeks=0)
    assert sim.shelf_weeks == 1

    sim.register_purchase(week=0, kg=10.0, price_eur=1.0)
    sim.begin_week(0)
    sim.finish_week(0, demand_kg=0.0)
    sim.begin_week(1)
    second = sim.finish_week(1, demand_kg=10.0)
    assert second.wasted_kg == 0.0, "still usable one week later"
    assert second.sold_kg == pytest.approx(10.0)

    sim.register_purchase(week=2, kg=10.0, price_eur=1.0)
    sim.begin_week(2)
    sim.finish_week(2, demand_kg=0.0)
    sim.begin_week(3)
    third = sim.finish_week(3, demand_kg=0.0)
    assert third.wasted_kg == 0.0
    sim.begin_week(4)
    fourth = sim.finish_week(4, demand_kg=0.0)
    assert fourth.wasted_kg == pytest.approx(10.0), "gone two weeks after arrival"


def test_expiry_happens_before_consumption() -> None:
    """Out-of-date stock must become waste, not mask this week's stockout."""
    sim = StockSimulator("p", capacity_kg=100.0, shelf_life_days=4, lag_weeks=0)
    sim.register_purchase(week=0, kg=10.0, price_eur=1.0)
    sim.begin_week(0)
    sim.finish_week(0, demand_kg=0.0)

    sim.begin_week(2)
    outcome = sim.finish_week(2, demand_kg=4.0)
    assert outcome.wasted_kg == pytest.approx(10.0)
    assert outcome.sold_kg == 0.0
    assert outcome.stockout_kg == pytest.approx(4.0)


def test_stockout_when_stock_runs_out() -> None:
    sim = StockSimulator("p", capacity_kg=100.0, shelf_life_days=28, lag_weeks=0)
    sim.register_purchase(week=0, kg=3.0, price_eur=1.0)
    sim.begin_week(0)
    outcome = sim.finish_week(0, demand_kg=8.0)

    assert outcome.sold_kg == pytest.approx(3.0)
    assert outcome.stockout_kg == pytest.approx(5.0)
    assert outcome.closing_stock_kg == pytest.approx(0.0)


def test_capacity_overflow_is_rejected_but_still_paid_for() -> None:
    sim = StockSimulator("p", capacity_kg=10.0, shelf_life_days=28, lag_weeks=1)
    sim.register_purchase(week=0, kg=25.0, price_eur=2.0)

    sim.begin_week(1)
    outcome = sim.finish_week(1, demand_kg=0.0)

    assert outcome.received_kg == pytest.approx(10.0)
    assert outcome.rejected_kg == pytest.approx(15.0)
    result = sim.result()
    assert result.cost_eur == pytest.approx(50.0), "paid for all 25 kg"
    assert result.kg_received == pytest.approx(10.0)


def test_weeks_must_increase() -> None:
    sim = StockSimulator("p", capacity_kg=10.0, shelf_life_days=28, lag_weeks=1)
    sim.begin_week(3)
    with pytest.raises(ValueError, match="weeks must increase"):
        sim.begin_week(3)


def test_negative_purchase_is_rejected() -> None:
    sim = StockSimulator("p", capacity_kg=10.0, shelf_life_days=28, lag_weeks=1)
    with pytest.raises(ValueError, match="negative kg"):
        sim.register_purchase(week=0, kg=-1.0, price_eur=1.0)


def test_simulate_plan_charges_only_the_measured_window() -> None:
    """An order placed before the window is simulated but not billed to it."""
    truth = _truth([(2.0, 10.0)] * 6)

    result = simulate_plan(
        purchases={0: 10.0, 1: 10.0, 2: 10.0},
        truth=truth,
        product="test",
        capacity_kg=100.0,
        shelf_life_days=365,
        lag_weeks=1,
        week_start=2,
        week_stop=5,
    )

    # Purchase week 1 covers week 2, week 2 covers week 3: both inside.
    # Purchase week 0 covers week 1, which is before the window: excluded.
    assert result.kg_purchased == pytest.approx(20.0)
    assert result.cost_eur == pytest.approx(40.0)


def test_simulate_plan_totals_cover_the_measured_weeks_only() -> None:
    truth = _truth([(1.0, 10.0)] * 6)
    result = simulate_plan(
        purchases={week: 10.0 for week in range(6)},
        truth=truth,
        product="test",
        capacity_kg=1000.0,
        shelf_life_days=365,
        lag_weeks=1,
        week_start=2,
        week_stop=5,
    )
    assert list(result.weeks["week"]) == [2, 3, 4]
    assert result.kg_demand == pytest.approx(30.0)
    assert result.kg_sold == pytest.approx(30.0)


def test_simulate_plan_rejects_a_purchase_outside_the_realised_range() -> None:
    truth = _truth([(1.0, 10.0)] * 3)
    with pytest.raises(IndexError, match="outside the realised range"):
        simulate_plan(
            purchases={9: 5.0},
            truth=truth,
            product="test",
            capacity_kg=100.0,
            shelf_life_days=365,
        )


def test_default_lag_is_the_documented_constant() -> None:
    truth = _truth([(1.0, 10.0)] * 4)
    sim_result = simulate_plan(
        purchases={0: 10.0},
        truth=truth,
        product="test",
        capacity_kg=100.0,
        shelf_life_days=365,
    )
    # With lag 1, week 0 has nothing and week 1 sells the ten kilos.
    assert sim_result.weeks.loc[0, "sold_kg"] == 0.0
    assert sim_result.weeks.loc[1, "sold_kg"] == pytest.approx(10.0)
    assert CONSUMPTION_LAG_WEEKS == 1
