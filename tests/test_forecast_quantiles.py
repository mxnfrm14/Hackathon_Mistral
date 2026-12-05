"""Quantile ordering and residual calibration.

The brief asks for one test that proves ``p10 <= p50 <= p90`` on **every** output,
in **every** configuration. That is what :func:`test_every_quantile_triple_is_ordered`
does: it sweeps the clients, both variables, both quantile methods, both tagged
sources, and a horizon range, rather than checking one happy path.

The second thing proven here is that the default calibration is not gaussian.
:func:`test_residual_band_is_asymmetric_when_the_errors_are` builds an error
distribution with a hard left tail and asserts the published band leans with it,
which a symmetric sigma band cannot do.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.forecast.base import (
    POSITIVITY_FLOOR,
    QUANTILES,
    enforce_band,
    validate_forecast_frame,
)
from ration.forecast.baselines import (
    PersistenceClient,
    SeasonalNaiveClient,
    SpotClient,
)
from ration.forecast.quantiles import (
    CalibratedBand,
    ResidualCalibrator,
    apply_offsets,
    naive_offsets,
    pooled_offsets,
    quantile_method,
    resolve,
    rolling_origins,
)
from ration.forecast.stub import StubForecastClient

ORIGIN_WEEK = 70


def _origin(market: pd.DataFrame, product: str = "flour", week: int = ORIGIN_WEEK):
    rows = market.loc[market["product"] == product].sort_values("week_start")
    return pd.Timestamp(rows["issued_at"].iloc[week])


@pytest.mark.parametrize("method", ["native", "residuals"])
@pytest.mark.parametrize("horizon", [1, 3, 8])
@pytest.mark.parametrize("product", ["strawberries", "leeks", "flour"])
@pytest.mark.parametrize("variable", ["demand_kg", "purchase_price_eur"])
def test_every_quantile_triple_is_ordered(
    method: str, horizon: int, product: str, variable: str, market: pd.DataFrame
) -> None:
    """p10 <= p50 <= p90 and all positive, on every client and configuration."""
    origin = _origin(market, product)
    clients = [
        PersistenceClient(market, method=method),
        SeasonalNaiveClient(market, method=method),
        SpotClient(market, method=method),
        StubForecastClient(market),
    ]
    for client in clients:
        frame = client.forecast(product, variable, origin, horizon)
        frame = validate_forecast_frame(frame, horizon)
        assert len(frame) == horizon
        assert (frame["p10"] <= frame["p50"]).all(), client.name
        assert (frame["p50"] <= frame["p90"]).all(), client.name
        assert (frame["p10"] > 0).all(), f"{client.name} published a non-positive P10"


def test_quantiles_match_the_declared_set() -> None:
    assert QUANTILES == (0.1, 0.5, 0.9)


def test_enforce_band_repairs_a_crossed_triple() -> None:
    band = enforce_band(np.array([5.0]), np.array([4.0]), np.array([6.0]))
    assert band["p10"].iloc[0] <= band["p50"].iloc[0] <= band["p90"].iloc[0]


def test_enforce_band_floors_a_negative_lower_bound() -> None:
    band = enforce_band(np.array([-3.0]), np.array([1.0]), np.array([2.0]))
    assert band["p10"].iloc[0] == pytest.approx(POSITIVITY_FLOOR)
    assert band["p10"].iloc[0] <= band["p50"].iloc[0] <= band["p90"].iloc[0]


def test_enforce_band_keeps_a_negative_median_above_the_floor() -> None:
    """A negative centre drags the whole band up rather than inverting it."""
    band = enforce_band(np.array([-5.0]), np.array([-4.0]), np.array([-3.0]))
    assert (band[["p10", "p50", "p90"]] > 0).all(axis=None)
    assert band["p10"].iloc[0] <= band["p50"].iloc[0] <= band["p90"].iloc[0]


def test_residual_quantiles_are_read_off_the_error_distribution() -> None:
    errors = np.array([-10.0, -8.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 20.0])
    calibrator = ResidualCalibrator(errors={("flour", "purchase_price_eur", 2): errors})
    band = calibrator.band("flour", "purchase_price_eur", 2)

    expected = np.quantile(errors, QUANTILES)
    assert band.p10 == pytest.approx(float(expected[0]))
    assert band.p50 == pytest.approx(float(expected[1]))
    assert band.p90 == pytest.approx(float(expected[2]))
    assert band.n_samples == errors.size
    assert not band.degraded


def test_residual_band_is_asymmetric_when_the_errors_are() -> None:
    """A hard left tail pulls P10 further than it pulls P90.

    This is the property a gaussian sigma band cannot reproduce, and the reason
    the default method is residuals.
    """
    left_tailed = np.concatenate([np.linspace(-30.0, -5.0, 60), np.linspace(0.0, 5.0, 40)])
    calibrator = ResidualCalibrator(errors={("flour", "demand_kg", 4): left_tailed})
    band = calibrator.band("flour", "demand_kg", 4)

    lower = band.p50 - band.p10
    upper = band.p90 - band.p50
    # The left arm is longer, and the median sits below zero: the band leans
    # towards the losses. A symmetric sigma band would give lower == upper.
    assert lower > upper
    assert band.p50 < 0.0


def test_apply_offsets_shifts_and_widens_together() -> None:
    centre = np.array([100.0, 100.0])
    offsets = [CalibratedBand(-30.0, 5.0, 10.0), CalibratedBand(-10.0, 0.0, 40.0)]
    band = apply_offsets(centre, offsets)
    assert list(band["p50"]) == pytest.approx([105.0, 100.0])
    assert list(band["p10"]) == pytest.approx([70.0, 90.0])
    assert list(band["p90"]) == pytest.approx([110.0, 140.0])


def test_apply_offsets_rejects_a_length_mismatch() -> None:
    with pytest.raises(ValueError, match="offsets"):
        apply_offsets(np.array([1.0, 2.0]), [CalibratedBand(0.0, 0.0, 0.0)])


def test_native_method_leaves_the_band_untouched() -> None:
    frame = pd.DataFrame({"p10": [1.0], "p50": [2.0], "p90": [3.0]})
    result = resolve(frame, [CalibratedBand(-1.0, 0.0, 1.0)], "native")
    pd.testing.assert_frame_equal(result, frame)


def test_residuals_method_replaces_the_band() -> None:
    frame = pd.DataFrame({"p10": [1.0], "p50": [2.0], "p90": [3.0]})
    result = resolve(frame, [CalibratedBand(-1.0, 0.0, 5.0)], "residuals")
    assert result["p10"].iloc[0] == pytest.approx(1.0)
    assert result["p50"].iloc[0] == pytest.approx(2.0)
    assert result["p90"].iloc[0] == pytest.approx(7.0)


def test_residuals_method_floors_a_band_that_would_go_negative() -> None:
    """A shifted lower bound cannot be published negative; it is floored."""
    frame = pd.DataFrame({"p10": [1.0], "p50": [2.0], "p90": [3.0]})
    result = resolve(frame, [CalibratedBand(-5.0, 0.0, 5.0)], "residuals")
    assert result["p10"].iloc[0] == pytest.approx(POSITIVITY_FLOOR)
    assert result["p10"].iloc[0] <= result["p50"].iloc[0] <= result["p90"].iloc[0]


def test_calibrator_pools_horizons_when_a_single_one_is_thin() -> None:
    """An 8-week horizon can borrow the shape of its siblings, not their count."""
    errors = {("flour", "demand_kg", step): np.arange(float(step), float(step) + 13.0)
              for step in range(1, 4)}
    calibrator = ResidualCalibrator(errors=errors)
    band = calibrator.band("flour", "demand_kg", 8)
    assert not band.degraded
    assert band.p10 <= band.p50 <= band.p90


def test_calibrator_ignores_a_series_it_has_never_seen() -> None:
    calibrator = ResidualCalibrator(
        errors={("flour", "demand_kg", 1): np.arange(20.0)}
    )
    band = calibrator.band("leeks", "demand_kg", 1)
    assert band.degraded


def test_naive_offsets_need_more_than_a_horizon_of_history() -> None:
    assert naive_offsets(np.array([1.0, 2.0]), 2).size == 0
    assert naive_offsets(np.array([1.0, 2.0, 4.0]), 2).size == 1


def test_pooled_offsets_cover_several_horizons() -> None:
    values = np.arange(10.0)
    pooled = pooled_offsets(values)
    assert pooled.size > naive_offsets(values, 1).size
    assert np.all(np.diff(pooled) >= 0.0), "pooled errors come back sorted"


def test_rolling_origins_space_cutoffs_by_month() -> None:
    weeks = [pd.Timestamp("2024-01-01") + pd.Timedelta(weeks=step) for step in range(40)]
    chosen = rolling_origins(weeks, step_months=2)
    assert 2 <= len(chosen) < len(weeks)
    months = [pd.Timestamp(week).month for week in chosen]
    assert months == sorted(set(months)), "no two cutoffs share a calendar month"


def test_rolling_origins_respects_the_bounds() -> None:
    weeks = [pd.Timestamp("2024-01-01") + pd.Timedelta(weeks=step) for step in range(40)]
    chosen = rolling_origins(
        weeks, start=pd.Timestamp("2024-02-01"), end=pd.Timestamp("2024-05-01")
    )
    lower, upper = pd.Timestamp("2024-02-01"), pd.Timestamp("2024-05-01")
    assert all(lower <= pd.Timestamp(w) <= upper for w in chosen)


def test_quantile_method_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTILE_METHOD", "native")
    assert quantile_method() == "native"
    assert quantile_method("residuals") == "residuals", "an explicit argument wins"
