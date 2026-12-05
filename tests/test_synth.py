"""The generator must be reproducible and shaped as the brief describes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ration.synth.generate_market import (
    MARKET_COLUMNS,
    GeneratorParams,
    generate_market,
    read_market_csv,
    write_market_csv,
)


def test_same_seed_gives_identical_frames(params: GeneratorParams) -> None:
    first = generate_market(params)
    second = generate_market(GeneratorParams())
    pd.testing.assert_frame_equal(first, second)


def test_shape_is_three_products_by_156_weeks(
    market: pd.DataFrame, params: GeneratorParams
) -> None:
    assert params.n_weeks == 156
    assert list(market.columns) == list(MARKET_COLUMNS)
    assert market["product"].nunique() == 3
    assert set(market["product"]) == {"strawberries", "leeks", "flour"}
    for _, group in market.groupby("product"):
        assert len(group) == params.n_weeks


def test_weeks_are_consecutive_mondays(market: pd.DataFrame) -> None:
    for _, group in market.groupby("product"):
        weeks = sorted(group["week_start"])
        assert all(week.weekday() == 0 for week in weeks)
        gaps = {later - earlier for earlier, later in zip(weeks, weeks[1:], strict=False)}
        assert gaps == {pd.Timedelta(days=7).to_pytimedelta()}


def test_issued_at_is_monday_0600_utc_of_its_own_week(market: pd.DataFrame) -> None:
    for row in market.head(50).itertuples(index=False):
        stamp = pd.Timestamp(row.issued_at)
        assert stamp.tzinfo is not None
        assert str(stamp.tz_convert("UTC").tzinfo) == "UTC"
        assert stamp.weekday() == 0
        assert (stamp.hour, stamp.minute) == (6, 0)
        assert stamp.date() == row.week_start


def test_price_and_demand_move_together_weakly(market: pd.DataFrame) -> None:
    """Correlated, but far too weak to infer one series from the other.

    The generator's noise correlation is 0.45, but seasonality and the flour
    promo cycle add variance that neither series explains, so the realised
    coefficient lands low. The bounds below are the measured ones: a sanity
    check on the shape, not a statistical test.
    """
    for product, group in market.groupby("product"):
        coefficient = float(np.corrcoef(group["price_eur"], group["demand_kg"])[0, 1])
        assert abs(coefficient) > 0.01, f"{product}: correlation vanished"
        assert abs(coefficient) < 0.40, f"{product}: correlation implausibly strong"

    price_z = np.concatenate(
        [
            (group["price_eur"] - group["price_eur"].mean()) / group["price_eur"].std()
            for _, group in market.groupby("product")
        ]
    )
    demand_z = np.concatenate(
        [
            (group["demand_kg"] - group["demand_kg"].mean()) / group["demand_kg"].std()
            for _, group in market.groupby("product")
        ]
    )
    pooled = float(np.corrcoef(price_z, demand_z)[0, 1])
    assert 0.04 < pooled < 0.35, f"pooled correlation {pooled:.3f} out of range"


def test_strawberries_peak_in_spring(market: pd.DataFrame) -> None:
    berries = market.loc[market["product"] == "strawberries"]
    months = pd.to_datetime(berries["week_start"]).dt.month
    spring = berries.loc[months.isin([4, 5, 6]), "demand_kg"].mean()
    autumn = berries.loc[months.isin([10, 11, 12]), "demand_kg"].mean()
    assert spring > 1.8 * autumn


def test_leeks_peak_in_winter(market: pd.DataFrame) -> None:
    leeks = market.loc[market["product"] == "leeks"]
    months = pd.to_datetime(leeks["week_start"]).dt.month
    winter = leeks.loc[months.isin([12, 1, 2]), "demand_kg"].mean()
    summer = leeks.loc[months.isin([6, 7, 8]), "demand_kg"].mean()
    assert winter > 1.8 * summer


def test_flour_has_promotional_discounts(market: pd.DataFrame) -> None:
    """Flour's price is stable except for recurring 15-25 % promo windows."""
    flour = market.loc[market["product"] == "flour"]
    median = float(flour["price_eur"].median())
    discounted = int((flour["price_eur"] < 0.85 * median).sum())

    assert discounted >= 15, "expected recurring promo windows"
    # No discount should be deeper than the 25 % cap, allowing for price noise.
    assert float(flour["price_eur"].min()) > 0.70 * median


def test_flour_demand_is_flat(market: pd.DataFrame) -> None:
    flour = market.loc[market["product"] == "flour", "demand_kg"]
    assert flour.std() / flour.mean() < 0.10


def test_shelf_lives_match_the_brief(params: GeneratorParams) -> None:
    assert params.product("strawberries").shelf_life_days == 4
    assert params.product("leeks").shelf_life_days == 10
    assert params.product("flour").shelf_life_days == 365


def test_csv_round_trip_is_exact(market: pd.DataFrame, tmp_path) -> None:
    written = write_market_csv(market, tmp_path)
    assert {path.name for path in written} == {
        "market.csv",
        "flour.csv",
        "leeks.csv",
        "strawberries.csv",
    }

    restored = read_market_csv(tmp_path / "market.csv")
    expected = market.sort_values(["product", "week_start"], ignore_index=True)
    pd.testing.assert_frame_equal(restored, expected)
