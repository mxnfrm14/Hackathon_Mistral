"""Flour's two-regime model: promotion detection, the calendar, and the override.

The claims under test are the ones that make the split worth having:

* promotion weeks are detected from a *trailing* baseline, so the flag for week
  ``t`` never depends on week ``t`` or later;
* the deflated history carries the base index, not the dips;
* a known promotion log overrides the predicted depth, because a promotion you
  have been told about is read, not forecast;
* the wrapped client changes flour's price and nothing else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.forecast.base import FORECAST_COLUMNS, validate_forecast_frame
from ration.forecast.baselines import PersistenceClient
from ration.forecast.flour import (
    FLOUR,
    PRICE,
    PROMO_THRESHOLD,
    FlourRegimeClient,
    PromoCalendar,
    base_price_history,
    detect_promos,
    find_promo_log,
    read_promo_log,
)

HORIZON = 6
ORIGIN_WEEK = 80


def _origin(market: pd.DataFrame, product: str = FLOUR, week: int = ORIGIN_WEEK):
    rows = market.loc[market["product"] == product].sort_values("week_start")
    return pd.Timestamp(rows["issued_at"].iloc[week])


def test_flour_promotions_are_detected(market: pd.DataFrame) -> None:
    flags = detect_promos(market)
    assert flags["is_promo"].any(), "the generator draws promos on flour"
    assert flags["is_promo"].mean() < 0.4, "promos are the exception, not the rule"
    promoted = flags.loc[flags["is_promo"]]
    assert (promoted["depth"] >= PROMO_THRESHOLD).all()
    assert (promoted["depth"] <= 0.95).all()


def test_detection_uses_a_trailing_baseline_only(market: pd.DataFrame) -> None:
    """Week t's flag must not move when week t or later changes.

    This is the leakage property of the detector, tested directly on synthetic
    data: rewriting the future must leave every past flag untouched.
    """
    flags = detect_promos(market)
    truncated = market.loc[market["issued_at"] <= _origin(market)].reset_index(drop=True)
    short_flags = detect_promos(truncated)

    overlap = len(short_flags)
    pd.testing.assert_series_equal(
        flags["is_promo"].iloc[:overlap].reset_index(drop=True),
        short_flags["is_promo"].reset_index(drop=True),
    )


def test_first_weeks_have_no_baseline_and_are_not_promoted(market: pd.DataFrame) -> None:
    flags = detect_promos(market)
    assert flags["baseline"].isna().iloc[0]
    assert not flags["is_promo"].iloc[0]


def test_deflated_history_raises_promotion_weeks_to_the_base(market: pd.DataFrame) -> None:
    deflated, flags = base_price_history(market)
    promoted_weeks = flags.loc[flags["is_promo"], "week_start"]
    assert len(promoted_weeks) > 0

    flour = deflated.loc[deflated["product"] == FLOUR]
    original = market.loc[market["product"] == FLOUR]
    by_week_deflated = dict(zip(flour["week_start"], flour["price_eur"], strict=True))
    by_week_original = dict(zip(original["week_start"], original["price_eur"], strict=True))

    for week in promoted_weeks:
        assert by_week_deflated[week] >= by_week_original[week], (
            "a promoted week must not stay discounted in the base index"
        )


def test_deflated_history_leaves_other_products_alone(market: pd.DataFrame) -> None:
    deflated, _ = base_price_history(market)
    leeks_before = market.loc[market["product"] == "leeks", "price_eur"].to_numpy()
    leeks_after = deflated.loc[deflated["product"] == "leeks", "price_eur"].to_numpy()
    np.testing.assert_allclose(leeks_before, leeks_after)


def test_promo_calendar_learns_probability_and_depth(market: pd.DataFrame) -> None:
    _, flags = base_price_history(market)
    calendar = PromoCalendar.learn(flags)

    assert calendar.n_weeks_observed > 0
    assert calendar.probability, "some calendar weeks must have a probability"
    assert all(0.0 <= value <= 1.0 for value in calendar.probability.values())
    assert 0.0 <= calendar.default_depth < 1.0


def test_calendar_respects_the_training_cutoff(market: pd.DataFrame) -> None:
    """Learning must not be shaped by the weeks after the cutoff."""
    _, flags = base_price_history(market)
    cutoff = flags["week_start"].iloc[60]
    calendar = PromoCalendar.learn(flags, train_end=cutoff)
    assert calendar.n_weeks_observed <= 61


def test_expected_depth_is_zero_outside_the_promoted_calendar_weeks(
    market: pd.DataFrame,
) -> None:
    _, flags = base_price_history(market)
    calendar = PromoCalendar.learn(flags)

    never_promoted = [
        week for week, probability in calendar.probability.items() if probability == 0.0
    ]
    if not never_promoted:
        pytest.skip("every calendar week saw a promotion; the case cannot arise here")

    target = pd.Timestamp("2024-01-01") + pd.Timedelta(weeks=never_promoted[0])
    assert calendar.expected_depth(target) == 0.0


def test_expected_depth_stays_a_fraction(market: pd.DataFrame) -> None:
    _, flags = base_price_history(market)
    calendar = PromoCalendar.learn(flags)
    for week in range(1, 53):
        target = pd.Timestamp("2024-01-01") + pd.Timedelta(weeks=week)
        depth = calendar.expected_depth(target)
        assert 0.0 <= depth < 1.0


def test_read_promo_log_normalises_percentages(tmp_path) -> None:
    path = tmp_path / "metro_promos.csv"
    pd.DataFrame(
        {"week_start": ["2024-03-04", "2024-03-11"], "discount": [20.0, 15.0]}
    ).to_csv(path, index=False)

    log = read_promo_log(path)
    assert list(log["discount"]) == pytest.approx([0.20, 0.15])


def test_read_promo_log_accepts_a_depth_column(tmp_path) -> None:
    path = tmp_path / "metro_promos.csv"
    pd.DataFrame(
        {"week_start": ["2024-03-04"], "depth": [0.18]}
    ).to_csv(path, index=False)

    assert read_promo_log(path)["discount"].iloc[0] == pytest.approx(0.18)


def test_read_promo_log_rejects_a_file_without_a_week_column(tmp_path) -> None:
    path = tmp_path / "metro_promos.csv"
    pd.DataFrame({"date": ["2024-03-04"], "discount": [0.2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing 'week_start'"):
        read_promo_log(path)


def test_read_promo_log_rejects_an_unknown_format(tmp_path) -> None:
    path = tmp_path / "metro_promos.xlsx"
    path.write_text("not a real workbook")
    with pytest.raises(ValueError, match="unsupported promotion log format"):
        read_promo_log(path)


def test_find_promo_log_returns_none_when_absent(tmp_path) -> None:
    assert find_promo_log(tmp_path) is None


def test_find_promo_log_prefers_csv(tmp_path) -> None:
    (tmp_path / "metro_promos.parquet").write_text("x")
    (tmp_path / "metro_promos.csv").write_text("week_start,discount\n")
    assert find_promo_log(tmp_path).name == "metro_promos.csv"


def test_regime_client_applies_the_expected_depth(market: pd.DataFrame) -> None:
    origin = _origin(market)
    base = PersistenceClient(market)
    client = FlourRegimeClient(base_client=base, history=market, name="persistence")

    frame = client.forecast(FLOUR, PRICE, origin, HORIZON)
    validate_forecast_frame(frame, HORIZON)

    # Ask for the depth the client itself would have used, i.e. from the
    # calendar learned on the weeks this decision can see.
    visible_last = client.visible_weeks(origin)[-1]
    depths = np.array(
        [client.expected_depth(week, visible_last) for week in frame["target_week"]]
    )
    undiscounted = base.forecast(FLOUR, PRICE, origin, HORIZON)["p50"].to_numpy()
    expected = undiscounted * (1.0 - depths)
    np.testing.assert_allclose(np.sort(frame["p50"].to_numpy()), np.sort(expected))


def test_regime_client_delegates_everything_else(market: pd.DataFrame) -> None:
    origin = _origin(market)
    base = PersistenceClient(market)
    client = FlourRegimeClient(base_client=base, history=market, name="persistence")

    for product, variable in (
        (FLOUR, "demand_kg"),
        ("leeks", PRICE),
        ("strawberries", "demand_kg"),
    ):
        pd.testing.assert_frame_equal(
            client.forecast(product, variable, origin, HORIZON),
            base.forecast(product, variable, origin, HORIZON),
        )


def test_regime_client_honours_the_frame_contract(market: pd.DataFrame) -> None:
    origin = _origin(market)
    client = FlourRegimeClient(
        base_client=PersistenceClient(market), history=market, name="persistence"
    )
    frame = client.forecast(FLOUR, PRICE, origin, HORIZON)
    assert list(frame.columns) == list(FORECAST_COLUMNS)
    assert (frame["p10"] <= frame["p50"]).all()
    assert (frame["p50"] <= frame["p90"]).all()


def test_known_promo_log_overrides_the_predicted_depth(
    market: pd.DataFrame, tmp_path
) -> None:
    """A promotion the team was told about is read, not forecast."""
    origin = _origin(market)
    base = PersistenceClient(market)

    # Forecast once with no log to learn which weeks are targeted.
    plain = FlourRegimeClient(base_client=base, history=market, name="persistence")
    frame = plain.forecast(FLOUR, PRICE, origin, HORIZON)
    target = frame["target_week"].iloc[0]

    path = tmp_path / "metro_promos.csv"
    pd.DataFrame(
        {"week_start": [target.isoformat()], "discount": [0.25]}
    ).to_csv(path, index=False)

    with_log = FlourRegimeClient(
        base_client=base, history=market, name="persistence", promo_path=path
    )
    assert with_log.expected_depth(target) == pytest.approx(0.25)
    assert with_log.expected_depth(target) != pytest.approx(plain.expected_depth(target))


def test_regime_client_does_not_peek_past_the_decision(market: pd.DataFrame) -> None:
    """The wrapped client's output is identical on a truncated history."""
    origin = _origin(market)
    truncated = market.loc[market["issued_at"] <= origin].reset_index(drop=True)

    with_future = FlourRegimeClient(
        base_client=PersistenceClient(market), history=market, name="persistence"
    ).forecast(FLOUR, PRICE, origin, HORIZON)
    without_future = FlourRegimeClient(
        base_client=PersistenceClient(truncated), history=truncated, name="persistence"
    ).forecast(FLOUR, PRICE, origin, HORIZON)
    pd.testing.assert_frame_equal(with_future, without_future)
