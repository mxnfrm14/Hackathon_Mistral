"""Bootstrap intervals, the placebo p-value, and the action table."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.backtest.stats import (
    Interval,
    action_table,
    bootstrap_cost_per_kg,
    bootstrap_difference,
    confusion_counts,
    cost_per_kg,
    placebo_p_value,
    summarise_placebo,
)


def _sample(seed: int = 0, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    kg = rng.uniform(20.0, 80.0, n)
    cost = kg * rng.uniform(2.0, 3.0, n)
    return cost, kg


def test_cost_per_kg_is_the_ratio_of_sums_not_the_mean_of_ratios() -> None:
    cost = np.array([10.0, 100.0])
    kg = np.array([10.0, 10.0])
    assert cost_per_kg(cost, kg) == pytest.approx(5.5)
    assert np.mean(cost / kg) == pytest.approx(5.5)  # equal here by construction

    # Where they differ, the pooled ratio is the one that matters.
    uneven_cost = np.array([1.0, 9.0])
    uneven_kg = np.array([1.0, 9.0])
    assert cost_per_kg(uneven_cost, uneven_kg) == pytest.approx(1.0)
    assert np.mean(uneven_cost / uneven_kg) == pytest.approx(1.0)


def test_bootstrap_interval_brackets_its_point_estimate() -> None:
    cost, kg = _sample()
    interval = bootstrap_cost_per_kg(cost, kg, resamples=200)

    assert isinstance(interval, Interval)
    assert interval.low <= interval.point <= interval.high
    assert interval.resamples == 200
    assert interval.point == pytest.approx(cost_per_kg(cost, kg))


def test_bootstrap_interval_is_reproducible_for_a_seed() -> None:
    cost, kg = _sample()
    first = bootstrap_cost_per_kg(cost, kg, resamples=150, seed=3)
    second = bootstrap_cost_per_kg(cost, kg, resamples=150, seed=3)
    assert (first.low, first.high) == (second.low, second.high)


def test_bootstrap_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        bootstrap_cost_per_kg(np.array([1.0, 2.0]), np.array([1.0]), resamples=10)


def test_difference_of_identical_series_is_zero() -> None:
    cost, kg = _sample()
    interval = bootstrap_difference(cost, kg, cost, kg, resamples=100)
    assert interval.point == pytest.approx(0.0)
    assert interval.low <= 0.0 <= interval.high


def test_difference_detects_a_freely_cheaper_strategy() -> None:
    cost, kg = _sample()
    interval = bootstrap_difference(cost * 0.5, kg, cost, kg, resamples=200)
    assert interval.point < 0.0
    assert interval.high < 0.0, "a 50 % discount must not straddle zero"


def test_interval_excludes_works_on_both_sides() -> None:
    interval = Interval(point=0.0, low=-1.0, high=1.0, level=0.95, resamples=10)
    assert not interval.excludes(0.5)
    assert interval.excludes(2.0)
    assert interval.excludes(-2.0)


def test_placebo_p_value_counts_placebo_doing_as_well() -> None:
    placebo = np.array([2.0, 2.5, 3.0, 3.5])
    # Cheaper than every placebo draw, so the placebo never matches it.
    assert placebo_p_value(1.0, placebo) == 0.0
    # More expensive than every draw: the placebo always does at least as well.
    assert placebo_p_value(4.0, placebo) == 1.0
    # Halfway: two of four draws are at or below.
    assert placebo_p_value(2.75, placebo) == pytest.approx(0.5)


def test_placebo_p_value_ignores_non_finite_draws() -> None:
    placebo = np.array([2.0, np.nan, 3.0, np.inf])
    assert placebo_p_value(2.5, placebo) == pytest.approx(0.5)


def test_placebo_summary_reports_mean_and_a_90_percent_band() -> None:
    values = np.arange(1.0, 101.0)
    mean, low, high = summarise_placebo(values)
    assert mean == pytest.approx(50.5)
    assert low < mean < high
    assert high - low > 80.0


def test_action_table_marks_a_well_timed_early_buy() -> None:
    prices = [2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    strategy = {0: 15.0}
    baseline = {0: 10.0}

    table = action_table(
        strategy, baseline, prices, lag_weeks=1, lookahead_weeks=4
    )
    assert len(table) == 1
    row = table.iloc[0]
    assert row["week"] == 0
    assert row["extra_kg"] == pytest.approx(5.0)
    assert bool(row["acted"])
    # Bought at 2.0 for a week that costs 3.0: the bet paid off.
    assert bool(row["useful"])


def test_action_table_flags_a_badly_timed_early_buy() -> None:
    prices = [3.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    table = action_table(
        {0: 15.0}, {0: 10.0}, prices, lag_weeks=1, lookahead_weeks=4
    )
    assert len(table) == 1
    assert not bool(table.iloc[0]["useful"])


def test_action_table_is_empty_without_a_deviation() -> None:
    table = action_table(
        {0: 10.0}, {0: 10.0}, [2.0] * 8, lag_weeks=1, lookahead_weeks=4
    )
    assert table.empty


def test_confusion_counts_fill_the_four_cells() -> None:
    acted = pd.Series([True, True, False, False])
    useful = pd.Series([True, False, True, False])
    assert confusion_counts(acted, useful) == {
        "acted_useful": 1,
        "acted_useless": 1,
        "idle_useful": 1,
        "idle_useless": 1,
    }
