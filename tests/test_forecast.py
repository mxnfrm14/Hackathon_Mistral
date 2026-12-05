"""Forecast clients: the nine-column contract, honesty about the future, scoring.

Two behaviours are tested separately because the module genuinely does two
things:

* under ``QUANTILE_METHOD=native`` a client's median follows its own rule —
  persistence repeats the last value, spot extends today's price, seasonal-naive
  reads last year. That is the model's claim, and it is asserted here;
* under the default ``residuals`` the published band is shifted by the empirical
  median error and widened by the empirical quantiles. The median is then
  *allowed* to differ from the naive centre, because a bias correction is the
  point; the tests assert the ordering invariant and the direction of the shift
  instead.

Conflating the two would either forbid bias correction or let a client quietly
stop being a baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.forecast.base import (
    FORECAST_COLUMNS,
    SOURCES,
    WEEK,
    ForecastPoint,
    frame_from_points,
    points_from_frame,
    validate_forecast_frame,
)
from ration.forecast.baselines import (
    PersistenceClient,
    SeasonalNaiveClient,
    SpotClient,
)
from ration.forecast.evaluate import (
    collect_predictions,
    interval_coverage,
    mae,
    pinball_loss,
    score_predictions,
)
from ration.forecast.quantiles import (
    MIN_RESIDUAL_SAMPLES,
    ResidualCalibrator,
    naive_offsets,
    quantile_method,
)
from ration.forecast.stub import StubForecastClient

HORIZON = 6
# Far enough in that seasonal-naive has a year of history behind it.
ORIGIN_WEEK = 60
BASELINES = [PersistenceClient, SeasonalNaiveClient, SpotClient]


def _issued_at(market: pd.DataFrame, product: str, week: int) -> pd.Timestamp:
    rows = market.loc[market["product"] == product].sort_values("week_start")
    return pd.Timestamp(rows["issued_at"].iloc[week])


@pytest.fixture
def origin(market: pd.DataFrame) -> pd.Timestamp:
    return _issued_at(market, "strawberries", ORIGIN_WEEK)


@pytest.mark.parametrize("client_class", BASELINES)
@pytest.mark.parametrize("variable", ["demand_kg", "purchase_price_eur"])
@pytest.mark.parametrize("method", ["native", "residuals"])
def test_every_baseline_honours_the_frame_contract(
    client_class, variable: str, method: str, market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    frame = client_class(market, method=method).forecast(
        "strawberries", variable, origin, HORIZON
    )

    assert list(frame.columns) == list(FORECAST_COLUMNS)
    assert len(frame) == HORIZON
    assert (frame["p10"] <= frame["p50"]).all()
    assert (frame["p50"] <= frame["p90"]).all()
    assert (frame["p10"] > 0).all(), "both variables are strictly positive"
    # Every row names itself: the contract is that a frame is self-describing.
    assert (frame["product"] == "strawberries").all()
    assert (frame["variable"] == variable).all()
    assert frame["source"].isin(SOURCES).all()
    assert (frame["issued_at"] == origin).all()
    # Every target is in the future, one week at a time.
    targets = list(frame["target_week"])
    assert targets == sorted(targets)
    assert len(set(targets)) == HORIZON
    assert targets[0] > origin.date()


@pytest.mark.parametrize("client_class", BASELINES)
@pytest.mark.parametrize("variable", ["demand_kg", "purchase_price_eur"])
@pytest.mark.parametrize("method", ["native", "residuals"])
def test_predictions_ignore_rows_published_after_the_decision(
    client_class, variable: str, method: str, market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    """The core anti-leakage guarantee, at the forecaster level.

    A forecaster handed the whole market must produce exactly what it produces
    when handed only the rows published at or before ``issued_at``. If it looked
    ahead, the two frames would differ.
    """
    truncated = market.loc[market["issued_at"] <= origin].reset_index(drop=True)

    with_future = client_class(market, method=method).forecast(
        "strawberries", variable, origin, HORIZON
    )
    without_future = client_class(truncated, method=method).forecast(
        "strawberries", variable, origin, HORIZON
    )
    pd.testing.assert_frame_equal(with_future, without_future)


def test_persistence_repeats_the_last_value_under_native(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    frame = PersistenceClient(market, method="native").forecast(
        "leeks", "demand_kg", origin, HORIZON
    )
    assert frame["p50"].nunique() == 1


def test_spot_repeats_the_current_price_under_native(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    frame = SpotClient(market, method="native").forecast(
        "flour", "purchase_price_eur", origin, HORIZON
    )
    assert frame["p50"].nunique() == 1


def test_spot_uses_the_calendar_week_mean_for_demand(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    """Spot on demand is the "usual for this time of year", not this week's value."""
    frame = SpotClient(market, method="native").forecast(
        "strawberries", "demand_kg", origin, HORIZON
    )
    # Only the rows the decision may see: the mean is taken over visible history,
    # so the expectation has to be too.
    visible = market.loc[
        (market["product"] == "strawberries") & (market["issued_at"] <= origin)
    ].sort_values("week_start")
    iso = pd.to_datetime(visible["week_start"]).dt.isocalendar().week
    by_week = visible.assign(iso=iso.to_numpy()).groupby("iso")["demand_kg"].mean()

    for row in frame.itertuples(index=False):
        target_iso = pd.Timestamp(row.target_week).isocalendar().week
        assert row.p50 == pytest.approx(float(by_week.loc[target_iso]))


def test_seasonal_naive_repeats_last_year_under_native(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    leeks = market.loc[market["product"] == "leeks"].sort_values("week_start")
    known = dict(zip(leeks["week_start"], leeks["demand_kg"], strict=True))

    client = SeasonalNaiveClient(market, method="native")
    frame = client.forecast("leeks", "demand_kg", origin, HORIZON)
    for row in frame.itertuples(index=False):
        last_year = row.target_week - WEEK * client.season_weeks
        assert row.p50 == pytest.approx(float(known[last_year]))


def test_residual_calibration_shifts_the_median(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    """Under ``residuals`` the median is bias-corrected, so it may move.

    Asserted as a difference rather than a value: persistence on a seasonal
    series has a non-zero median error, and correcting it is the reason the
    default method exists.
    """
    native = PersistenceClient(market, method="native").forecast(
        "strawberries", "demand_kg", origin, HORIZON
    )
    calibrated = PersistenceClient(market, method="residuals").forecast(
        "strawberries", "demand_kg", origin, HORIZON
    )
    assert (calibrated["p10"] <= calibrated["p50"]).all()
    assert (calibrated["p50"] <= calibrated["p90"]).all()
    assert not np.allclose(native["p50"], calibrated["p50"])


def test_naive_datetime_is_rejected(market: pd.DataFrame) -> None:
    """A naive timestamp would leak or drop rows depending on the timezone."""
    with pytest.raises(ValueError, match="timezone-aware"):
        PersistenceClient(market).forecast(
            "leeks", "demand_kg", pd.Timestamp("2023-01-02 06:00"), HORIZON
        )


def test_unknown_variable_is_rejected(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    with pytest.raises(ValueError, match="unknown variable"):
        PersistenceClient(market).forecast("leeks", "price_eur", origin, HORIZON)


def _frame(**overrides: object) -> pd.DataFrame:
    """A valid single-row frame, with fields overridable per test."""
    base = {
        "product": "leeks",
        "variable": "demand_kg",
        "issued_at": pd.Timestamp("2023-01-02 06:00", tz="UTC"),
        "target_week": pd.Timestamp("2023-01-09").date(),
        "source": "persistence",
        "model_size": "",
        "p10": 4.0,
        "p50": 5.0,
        "p90": 6.0,
    }
    base.update(overrides)
    return pd.DataFrame([base])


def test_frame_validator_rejects_crossed_quantiles() -> None:
    with pytest.raises(ValueError, match="p10 <= p50 <= p90"):
        validate_forecast_frame(_frame(p10=5.0, p50=4.0), 1)


def test_frame_validator_rejects_a_target_in_a_finished_week() -> None:
    """A week that has already ended is a fact, not a forecast.

    The decision instant is 2023-01-02, so its week starts that Monday. A target
    of 2022-12-26 is in a week that finished before the decision: the client
    could have read its actual. The week *containing* the decision is allowed,
    because it has not finished yet -- a client fed by a lagging export
    legitimately forecasts it, and the team's Timestral client does exactly that.
    """
    with pytest.raises(ValueError, match="must not precede the decision week"):
        validate_forecast_frame(
            _frame(target_week=pd.Timestamp("2022-12-26").date()), 1
        )


def test_frame_validator_allows_a_target_in_the_decision_week() -> None:
    """The current week is not yet observed, so forecasting it is legitimate."""
    frame = validate_forecast_frame(
        _frame(target_week=pd.Timestamp("2023-01-02").date()), 1
    )
    assert frame["target_week"].iloc[0] == pd.Timestamp("2023-01-02").date()


def test_frame_validator_accepts_a_core_only_frame() -> None:
    """The engine's clients return four columns; that must still validate."""
    core = _frame().loc[:, ["target_week", "p10", "p50", "p90"]]
    out = validate_forecast_frame(core, 1)
    assert list(out.columns) == ["target_week", "p10", "p50", "p90"]


def test_frame_validator_rejects_a_missing_core_column() -> None:
    """Metadata is optional; a quantile column is not."""
    broken = _frame().drop(columns=["p50"])
    with pytest.raises(ValueError, match="missing columns"):
        validate_forecast_frame(broken, 1)


def test_frame_validator_does_not_invent_missing_metadata() -> None:
    """A frame without `source` must not come back with a guessed one."""
    core = _frame().drop(columns=["source"])
    out = validate_forecast_frame(core, 1)
    assert "source" not in out.columns


def test_frame_validator_rejects_an_unknown_source() -> None:
    with pytest.raises(ValueError, match="unknown source"):
        validate_forecast_frame(_frame(source="made_up"), 1)


def test_points_round_trip_through_the_frame(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    frame = SeasonalNaiveClient(market, method="native").forecast(
        "leeks", "demand_kg", origin, HORIZON
    )
    points = points_from_frame(frame)
    assert len(points) == HORIZON
    assert all(isinstance(point, ForecastPoint) for point in points)

    rebuilt = frame_from_points(points)
    assert list(rebuilt.columns) == list(FORECAST_COLUMNS)
    pd.testing.assert_frame_equal(
        rebuilt.reset_index(drop=True), frame.reset_index(drop=True)
    )


def test_quantile_method_defaults_to_residuals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUANTILE_METHOD", raising=False)
    assert quantile_method() == "residuals"


def test_quantile_method_rejects_an_unknown_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUANTILE_METHOD", "gaussian_sigma")
    with pytest.raises(ValueError, match="unknown QUANTILE_METHOD"):
        quantile_method()


def test_naive_offsets_are_the_h_step_persistence_errors() -> None:
    values = np.array([10.0, 11.0, 13.0, 12.0, 15.0])
    offsets = naive_offsets(values, 2)
    # e_t = v[t] - v[t-2], for t = 2, 3, 4.
    np.testing.assert_allclose(offsets, np.sort(np.array([3.0, 1.0, 2.0])))


def test_calibrator_falls_back_rather_than_degrading_silently() -> None:
    """A series with too few residuals still gets a usable, non-degenerate band."""
    calibrator = ResidualCalibrator()
    band = calibrator.band("leeks", "demand_kg", 3, fallback=np.arange(20.0))
    assert not band.degraded
    assert band.n_samples == 20
    assert band.p10 < band.p50 < band.p90


def test_calibrator_reports_degraded_when_it_has_nothing() -> None:
    band = ResidualCalibrator().band("leeks", "demand_kg", 3)
    assert band.degraded
    assert band.n_samples == 0
    assert MIN_RESIDUAL_SAMPLES > 0


def test_stub_oracle_beats_every_baseline_on_mae(market: pd.DataFrame) -> None:
    """The noisy oracle is a quality ceiling: nothing honest may beat it."""
    origins = [_issued_at(market, "leeks", week) for week in (ORIGIN_WEEK, ORIGIN_WEEK + 5)]
    clients = [
        PersistenceClient(market),
        SeasonalNaiveClient(market),
        SpotClient(market),
        StubForecastClient(market),
    ]
    scored = collect_predictions(
        clients=clients,
        truth=market,
        origin_weeks=origins,
        products=["leeks"],
        variables=["purchase_price_eur"],
        horizon_weeks=4,
    )
    assert len(scored) == len(clients) * len(origins) * 4

    summary = score_predictions(scored)
    by_model = dict(zip(summary["model"], summary["mae"], strict=True))
    oracle = by_model["stub"]
    for baseline, value in by_model.items():
        if baseline != "stub":
            assert oracle < value, f"{baseline} beat the oracle"


def test_stub_is_deterministic_for_the_same_query(market: pd.DataFrame) -> None:
    origin = _issued_at(market, "leeks", ORIGIN_WEEK)
    first = StubForecastClient(market).forecast("leeks", "demand_kg", origin, 4)
    second = StubForecastClient(market).forecast("leeks", "demand_kg", origin, 4)
    pd.testing.assert_frame_equal(first, second)


def test_stub_noise_grows_with_the_horizon() -> None:
    client = StubForecastClient(pd.DataFrame(), noise_log_sigma=0.02)
    assert client.sigma_at(1) < client.sigma_at(4) < client.sigma_at(8)


def test_scoring_functions_match_hand_computed_values() -> None:
    actual = np.array([10.0, 20.0])
    predicted = np.array([12.0, 18.0])
    assert mae(actual, predicted) == pytest.approx(2.0)

    # Pinball: an over-prediction at q=0.1 is penalised 0.9 * error.
    assert pinball_loss(np.array([10.0]), np.array([12.0]), 0.1) == pytest.approx(1.8)
    # An under-prediction at q=0.1 is penalised 0.1 * error.
    assert pinball_loss(np.array([10.0]), np.array([8.0]), 0.1) == pytest.approx(0.2)

    coverage = interval_coverage(
        np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0]), np.array([2.0, 2.0, 2.0])
    )
    assert coverage == pytest.approx(2.0 / 3.0)
