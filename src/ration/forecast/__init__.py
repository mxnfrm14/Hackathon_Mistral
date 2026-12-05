"""Forecast module: 8-week quantile forecasts for demand and purchase price.

The public surface, and what the rest of the team implements to plug in:

``ForecastClient`` / ``ForecastPoint`` / ``FORECAST_COLUMNS``
    The inter-team contract. A model implements one method::

        forecast(product: str, variable: str, issued_at: datetime,
                 horizon_weeks: int = 8) -> pd.DataFrame

    and returns one row per target week with the nine columns of
    ``FORECAST_COLUMNS``.

``PersistenceClient``, ``SeasonalNaiveClient``, ``SpotClient``
    The baselines every model has to beat. No network, no key.

``StubForecastClient``
    The noisy oracle: a quality ceiling, correctly labelled, never shipped.

``TimestralAdapter``
    The main model. The team's ``TimestralForecastClient`` talks to their API;
    this adapter is all this module adds, turning its four-column answer into the
    nine-column contract. It emits the model's own native quantiles, uncalibrated.

``FlourRegimeClient``
    Flour's two-regime V2 model: base price × promotion depth.

``plan_cost``, ``expected_saving``, ``carrying_cost``
    The economics helpers the cost sub-agent calls.
"""

from __future__ import annotations

from ration.forecast.base import (
    CORE_COLUMNS,
    FORECAST_COLUMNS,
    QUANTILES,
    SOURCES,
    ForecastClient,
    ForecastPoint,
    enrich_frame,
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
from ration.forecast.flour import (
    FlourRegimeClient,
    PromoCalendar,
    base_price_history,
    detect_promos,
    find_promo_log,
    read_promo_log,
)
from ration.forecast.history import HistorySource, load_history, load_history_with_source
from ration.forecast.metrics import (
    BlindWindowSealed,
    blind_allowed,
    coverage_table,
    make_slices,
    overall_verdict,
    pinball_total,
    score_by_horizon,
    summarise_by_model,
    verdict_by_product,
)
from ration.forecast.quantiles import (
    CalibratedBand,
    ResidualCalibrator,
    quantile_method,
    resolve,
    rolling_origins,
)
from ration.forecast.savings import carrying_cost, expected_saving, plan_cost
from ration.forecast.stub import StubForecastClient
from ration.forecast.timestral_adapter import (
    TimestralAdapter,
    default_client,
    describe_case,
    team_client_class,
)

__all__ = [
    # contract
    "CORE_COLUMNS",
    "FORECAST_COLUMNS",
    "QUANTILES",
    "SOURCES",
    "ForecastClient",
    "ForecastPoint",
    "enrich_frame",
    "frame_from_points",
    "points_from_frame",
    "validate_forecast_frame",
    # baselines
    "PersistenceClient",
    "SeasonalNaiveClient",
    "SpotClient",
    # main model
    "TimestralAdapter",
    "default_client",
    "describe_case",
    "team_client_class",
    # stub
    "StubForecastClient",
    # flour
    "FlourRegimeClient",
    "PromoCalendar",
    "base_price_history",
    "detect_promos",
    "find_promo_log",
    "read_promo_log",
    # history
    "HistorySource",
    "load_history",
    "load_history_with_source",
    # quantiles
    "CalibratedBand",
    "ResidualCalibrator",
    "quantile_method",
    "resolve",
    "rolling_origins",
    # metrics
    "BlindWindowSealed",
    "blind_allowed",
    "coverage_table",
    "collect_predictions",
    "interval_coverage",
    "mae",
    "make_slices",
    "overall_verdict",
    "pinball_loss",
    "pinball_total",
    "score_by_horizon",
    "score_predictions",
    "summarise_by_model",
    "verdict_by_product",
    # economics
    "carrying_cost",
    "expected_saving",
    "plan_cost",
]
