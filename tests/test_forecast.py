"""Forecast clients: contract, honesty about the future, and scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.forecast.base import (
    FORECAST_COLUMNS,
    WEEK,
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
from ration.forecast.stub import StubForecastClient

HORIZON = 6
# Far enough in that seasonal-naive has a year of history behind it.
ORIGIN_WEEK = 60


def _issued_at(market: pd.DataFrame, product: str, week: int) -> pd.Timestamp:
    rows = market.loc[market["product"] == product].sort_values("week_start")
    return pd.Timestamp(rows["issued_at"].iloc[week])


@pytest.fixture
def origin(market: pd.DataFrame) -> pd.Timestamp:
    return _issued_at(market, "strawberries", ORIGIN_WEEK)


@pytest.mark.parametrize(
    "client_class", [PersistenceClient, SeasonalNaiveClient, SpotClient]
)
@pytest.mark.parametrize("variable", ["demand_kg", "purchase_price_eur"])
def test_every_baseline_honours_the_frame_contract(
    client_class, variable: str, market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    frame = client_class(market).forecast("strawberries", variable, origin, HORIZON)

    assert list(frame.columns) == list(FORECAST_COLUMNS)
    assert len(frame) == HORIZON
    assert (frame["p10"] <= frame["p50"]).all()
    assert (frame["p50"] <= frame["p90"]).all()
    assert (frame["p10"] > 0).all(), "both variables are strictly positive"
    # Every target is in the future, one week at a time.
    targets = list(frame["target_week"])
    assert targets == sorted(targets)
    assert len(set(targets)) == HORIZON
    assert targets[0] > origin.date()


@pytest.mark.parametrize(
    "client_class", [PersistenceClient, SeasonalNaiveClient, SpotClient]
)
@pytest.mark.parametrize("variable", ["demand_kg", "purchase_price_eur"])
def test_predictions_ignore_rows_published_after_the_decision(
    client_class, variable: str, market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    """The core anti-leakage guarantee, at the forecaster level.

    A forecaster handed the whole market must produce exactly what it produces
    when handed only the rows published at or before ``issued_at``. If it looked
    ahead, the two frames would differ.
    """
    truncated = market.loc[market["issued_at"] <= origin].reset_index(drop=True)

    with_future = client_class(market).forecast(
        "strawberries", variable, origin, HORIZON
    )
    without_future = client_class(truncated).forecast(
        "strawberries", variable, origin, HORIZON
    )
    pd.testing.assert_frame_equal(with_future, without_future)


def test_persistence_repeats_the_last_value(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    frame = PersistenceClient(market).forecast(
        "leeks", "demand_kg", origin, HORIZON
    )
    assert frame["p50"].nunique() == 1


def test_spot_repeats_the_current_price(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    frame = SpotClient(market).forecast(
        "flour", "purchase_price_eur", origin, HORIZON
    )
    assert frame["p50"].nunique() == 1


def test_seasonal_naive_repeats_last_year(
    market: pd.DataFrame, origin: pd.Timestamp
) -> None:
    leeks = market.loc[market["product"] == "leeks"].sort_values("week_start")
    known = dict(zip(leeks["week_start"], leeks["demand_kg"], strict=True))

    client = SeasonalNaiveClient(market)
    frame = client.forecast("leeks", "demand_kg", origin, HORIZON)
    for row in frame.itertuples(index=False):
        last_year = row.target_week - WEEK * client.season_weeks
        assert row.p50 == pytest.approx(float(known[last_year]))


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


def test_frame_validator_rejects_crossed_quantiles() -> None:
    broken = pd.DataFrame(
        {
            "target_week": [pd.Timestamp("2023-01-09").date()],
            "p10": [5.0],
            "p50": [4.0],
            "p90": [6.0],
        }
    )
    with pytest.raises(ValueError, match="p10 <= p50 <= p90"):
        validate_forecast_frame(broken, 1)


def test_stub_oracle_beats_every_baseline_on_mae(market: pd.DataFrame) -> None:
    """The noisy oracle is a quality ceiling: nothing else may beat it."""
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
    oracle = by_model["stub_truth_oracle"]
    for baseline, value in by_model.items():
        if baseline != "stub_truth_oracle":
            assert oracle < value, f"{baseline} beat the oracle"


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
