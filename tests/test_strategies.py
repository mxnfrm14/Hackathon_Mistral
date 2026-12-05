"""The strategy contract, and the five implementations of it."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from ration.backtest.strategies import (
    AlwaysEarly,
    BuyAsNeeded,
    PipelineStrategy,
    PlaceboStrategy,
    Purchase,
    SeasonalNaiveBuyer,
    WeekContext,
    default_strategies,
)

HORIZON = 8
START = date(2023, 1, 2)  # a Monday
# Long enough that every offset the strategies look at resolves to a date.
WEEKS = tuple(START + timedelta(weeks=step) for step in range(120))


def _frame(week: int, values: dict[int, float]) -> pd.DataFrame:
    """A forecast frame whose target weeks are ``week + offset``."""
    rows = [
        {
            "target_week": WEEKS[week + offset],
            "p10": value * 0.9,
            "p50": value,
            "p90": value * 1.1,
        }
        for offset, value in values.items()
    ]
    return pd.DataFrame(rows)


def _ctx(
    week: int = 60,
    *,
    demand: dict[int, float] | None = None,
    price: dict[int, float] | None = None,
    shelf_life_days: int = 365,
    stock_kg: float = 0.0,
    history: pd.DataFrame | None = None,
) -> WeekContext:
    demand = demand if demand is not None else {step: 10.0 for step in range(1, HORIZON + 1)}
    price = price if price is not None else {step: 2.0 for step in range(1, HORIZON + 1)}
    return WeekContext(
        week=week,
        product="flour",
        as_of=pd.Timestamp(WEEKS[week], tz="UTC") + pd.Timedelta(hours=6),
        history=history if history is not None else pd.DataFrame(),
        forecasts={
            "demand_kg": _frame(week, demand),
            "purchase_price_eur": _frame(week, price),
        },
        stock_kg=stock_kg,
        capacity_kg=1000.0,
        shelf_life_days=shelf_life_days,
        lag_weeks=1,
        weeks=WEEKS,
    )


def test_purchase_rejects_negative_values() -> None:
    with pytest.raises(ValueError, match="week must be >= 0"):
        Purchase(week=-1, kg=1.0)
    with pytest.raises(ValueError, match="kg must be >= 0"):
        Purchase(week=0, kg=-1.0)


def test_context_helpers_read_the_right_offsets() -> None:
    ctx = _ctx(demand={1: 11.0, 3: 33.0}, price={4: 4.0})
    assert ctx.target_date(1) == WEEKS[61]
    assert ctx.demand_forecast(1) == pytest.approx(11.0)
    assert ctx.demand_forecast(3) == pytest.approx(33.0)
    assert ctx.price_forecast(4) == pytest.approx(4.0)
    assert ctx.price_forecast(5) is None, "offset outside the frame"
    assert ctx.target_date(1000) is None, "offset outside the calendar"


def test_context_history_lookup_only_returns_known_weeks() -> None:
    history = pd.DataFrame(
        {"week_start": [WEEKS[59], WEEKS[58]], "demand_kg": [50.0, 40.0]}
    )
    ctx = _ctx(history=history)
    assert ctx.history_for(-1) == pytest.approx(50.0)
    assert ctx.history_for(-2) == pytest.approx(40.0)
    assert ctx.history_for(-5) is None, "not in the history frame"


def test_buy_as_needed_orders_the_week_it_covers() -> None:
    plan = BuyAsNeeded().decide(_ctx(week=60, demand={1: 17.0}))
    assert plan == [Purchase(week=60, kg=17.0)]


def test_seasonal_naive_buyer_copies_last_year() -> None:
    history = pd.DataFrame({"week_start": [WEEKS[60 - 52]], "demand_kg": [23.0]})
    plan = SeasonalNaiveBuyer().decide(_ctx(week=60, history=history))
    assert plan == [Purchase(week=60, kg=23.0)]


def test_seasonal_naive_buyer_falls_back_to_the_forecast() -> None:
    plan = SeasonalNaiveBuyer().decide(_ctx(week=60, demand={1: 12.0}))
    assert plan == [Purchase(week=60, kg=12.0)]


def test_always_early_reaches_one_more_week_ahead() -> None:
    ctx = _ctx(week=60, demand={1: 10.0, 2: 44.0})
    plan = AlwaysEarly(lead_weeks=1).decide(ctx)
    assert plan == [Purchase(week=60, kg=44.0)]
    # And the extra lead is configurable.
    assert AlwaysEarly(lead_weeks=3).decide(
        _ctx(week=60, demand={1: 10.0, 4: 99.0})
    ) == [Purchase(week=60, kg=99.0)]


def test_pipeline_stays_put_when_the_price_is_flat() -> None:
    strategy = PipelineStrategy()
    context = _ctx(price={step: 2.0 for step in range(1, 9)})
    assert strategy.decide(context) == [Purchase(week=60, kg=10.0)]


def test_pipeline_buys_early_on_a_forward_price_rise() -> None:
    strategy = PipelineStrategy()
    # P50 rises 25 % four weeks out, shelf life allows it.
    price = {1: 2.0, 2: 2.0, 3: 2.0, 4: 2.0, 5: 2.5, 6: 2.0}
    plan = strategy.decide(_ctx(price=price))

    # Need for the coverage week is 10 kg; the extra 25 % rides along.
    assert len(plan) == 1
    assert plan[0].week == 60
    assert plan[0].kg == pytest.approx(12.5)


def test_pipeline_credits_the_early_purchase_against_its_coverage_week() -> None:
    strategy = PipelineStrategy()
    price = {1: 2.0, 2: 2.0, 3: 2.0, 4: 2.0, 5: 2.5, 6: 2.0}

    first = strategy.decide(_ctx(week=60, price=price))
    assert first[0].kg == pytest.approx(12.5)

    # Four weeks later the credited 2.5 kg is deducted from that week's order.
    later = strategy.decide(_ctx(week=64, price={step: 2.0 for step in range(1, 9)}))
    assert len(later) == 1
    assert later[0].kg == pytest.approx(7.5)


def test_pipeline_ignores_the_signal_when_shelf_life_is_short() -> None:
    strategy = PipelineStrategy()
    price = {1: 2.0, 2: 2.0, 3: 2.0, 4: 2.0, 5: 2.5, 6: 2.0}
    # Leeks: ten days is under the 28-day minimum, so the goods would rot.
    plan = strategy.decide(_ctx(price=price, shelf_life_days=10))
    assert plan == [Purchase(week=60, kg=10.0)]


def test_pipeline_needs_more_than_the_threshold() -> None:
    strategy = PipelineStrategy(rise_threshold=0.08)
    # A 7.5 % rise is under the 8 % bar, so nothing moves.
    assert strategy.decide(_ctx(price={1: 2.0, 5: 2.15, 9: 2.0})) == [
        Purchase(week=60, kg=10.0)
    ]
    # A 9 % rise clears it.
    assert strategy.decide(_ctx(price={1: 2.0, 5: 2.18, 9: 2.0}))[0].kg == pytest.approx(
        12.5
    )


def test_placebo_keeps_volumes_and_only_moves_the_week() -> None:
    price = {1: 2.0, 2: 2.0, 3: 2.0, 4: 2.0, 5: 2.5, 6: 2.0}
    placebo = PlaceboStrategy(seed=7)
    pipeline = PipelineStrategy()

    expected = pipeline.decide(_ctx(week=60, price=price))[0]
    for _ in range(20):
        plan = placebo.decide(_ctx(week=60, price=price))
        assert len(plan) == 1
        assert plan[0].kg == pytest.approx(expected.kg)
        assert 0 <= plan[0].week - 60 <= placebo.max_shift


def test_placebo_never_orders_in_the_past() -> None:
    placebo = PlaceboStrategy(seed=1, max_shift=2)
    for week in range(58, 70):
        plan = placebo.decide(_ctx(week=week))
        assert plan[0].week >= week


def test_placebo_is_reproducible_for_a_given_seed() -> None:
    def run(seed: int) -> list[int]:
        placebo = PlaceboStrategy(seed=seed)
        return [placebo.decide(_ctx(week=60))[0].week for _ in range(25)]

    assert run(3) == run(3)
    assert run(3) != run(4), "different seeds should differ somewhere"


def test_placebo_draws_both_shifts() -> None:
    placebo = PlaceboStrategy(seed=11, max_shift=2)
    shifts = {placebo.decide(_ctx(week=60))[0].week - 60 for _ in range(200)}
    assert shifts == {0, 1, 2}


def test_default_strategies_are_the_five_from_the_brief() -> None:
    names = [strategy.name for strategy in default_strategies()]
    assert names == [
        "buy_as_needed",
        "seasonal_naive",
        "always_early",
        "pipeline",
        "placebo",
    ]
