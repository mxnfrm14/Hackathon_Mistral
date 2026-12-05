"""The forecast interface the engine talks to, plus its shared plumbing.

The engine never knows which forecaster it is using. It only knows this
protocol::

    forecast(product, variable, issued_at, horizon_weeks) -> DataFrame

where the returned frame has one row per target week and the columns
``product, variable, issued_at, target_week, source, model_size, p10, p50, p90``.

Two rules make the interface safe:

* a forecaster receives ``issued_at`` and must return nothing derived from a row
  published after it;
* the returned frame is self-contained. The engine reads it and nothing else,
  so a real model can replace a baseline without touching the engine.

The nine columns are the inter-team contract. ``p10/p50/p90`` are what the
engine consumes; ``product``, ``variable``, ``issued_at``, ``source`` and
``model_size`` travel with the numbers so a frame is self-describing: a scored
row can be traced back to the model that produced it and to the instant it was
allowed to know, without a side table that could drift out of sync.

Two shapes are accepted, and the difference is deliberate. ``CORE_COLUMNS`` is
the minimum the backtest engine needs, and it is what the model clients written
by the rest of the team return. ``FORECAST_COLUMNS`` adds the five metadata
columns this module wants in order to attribute a number to a model. A frame is
never silently upgraded: :func:`validate_forecast_frame` validates whatever is
there, and :func:`enrich_frame` is the explicit step that adds the metadata, used
by the adapter that wraps a teammate's client.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from ration.config import VARIABLES, truth_column

# Quantiles every forecaster must produce.
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)

# Every ``source`` value the module is allowed to emit. A closed set, so a typo
# in a new client shows up in review instead of splitting a group-by silently.
# ``timestral_events`` is a distinct value rather than a flag on ``timestral``
# because the report groups by source: the two variants are two models, and one
# of them was given the event calendar.
SOURCES: tuple[str, ...] = (
    "timestral",
    "timestral_events",
    "persistence",
    "seasonal_naive",
    "spot",
    "stub",
)

# The minimum a forecast frame must carry for the backtest engine to consume it,
# and the shape the engine's own clients return.
CORE_COLUMNS: tuple[str, ...] = ("target_week", "p10", "p50", "p90")

# The metadata columns this module adds so a row names its model and the instant
# it was allowed to know.
METADATA_COLUMNS: tuple[str, ...] = (
    "product",
    "variable",
    "issued_at",
    "source",
    "model_size",
)

# Columns of a forecast frame, in order. This is the inter-team contract.
FORECAST_COLUMNS: tuple[str, ...] = (
    "product",
    "variable",
    "issued_at",
    "target_week",
    "source",
    "model_size",
    "p10",
    "p50",
    "p90",
)

# A weekly row for week W is published on the Monday of W. Forecasts describe
# whole weeks, so a horizon of h means "the h weeks after the week containing
# issued_at".
WEEK = timedelta(weeks=1)

# Log-space standard deviation used when there is not enough history to measure
# volatility. Deliberately wide: a baseline should not look overconfident.
DEFAULT_LOG_SIGMA = 0.15

# Two-sided 80 % normal quantile factor, for q = 0.1 and q = 0.9.
_Z80 = 1.2815515655446004

# Quantiles will not silently report a non-positive price or demand: a zero or
# negative lower bound would make the interval meaningless and would break
# downstream cost arithmetic. Floored rather than clipped to zero so that a
# ratio involving the bound stays finite.
POSITIVITY_FLOOR = 1e-6


@dataclass(frozen=True)
class ForecastPoint:
    """One quantile triple for one target week.

    The dataclass is the reference form of a forecast row; the DataFrame is the
    transport form. Converting between them is lossless, which is what the
    ``points_from_frame`` / ``frame_from_points`` pair is for.
    """

    product: str
    variable: str
    issued_at: pd.Timestamp
    target_week: date
    source: str
    model_size: str
    p10: float
    p50: float
    p90: float


@runtime_checkable
class ForecastClient(Protocol):
    """A forecaster. Implement this, and the engine can use your model."""

    name: str

    def forecast(
        self,
        product: str,
        variable: str,
        issued_at: pd.Timestamp | object,
        horizon_weeks: int = 8,
    ) -> pd.DataFrame:
        """Predict ``variable`` for the weeks after ``issued_at``.

        Parameters
        ----------
        product:
            One of the product names in the market.
        variable:
            ``"demand_kg"`` or ``"purchase_price_eur"``.
        issued_at:
            The decision instant. Only rows published at or before this
            instant may influence the result.
        horizon_weeks:
            How many weekly targets to return, starting the week after the
            week containing ``issued_at``.

        Returns
        -------
        DataFrame with the columns of ``FORECAST_COLUMNS``: one row per target
        week, oldest first.
        """
        ...


def check_variable(variable: str) -> str:
    """Reject unknown variables early, with the valid names listed."""
    if variable not in VARIABLES:
        raise ValueError(f"unknown variable {variable!r}, expected one of {VARIABLES}")
    return variable


def check_horizon(horizon_weeks: int) -> int:
    if horizon_weeks < 1:
        raise ValueError(f"horizon_weeks must be >= 1, got {horizon_weeks}")
    return horizon_weeks


def check_source(source: str) -> str:
    """Reject a ``source`` outside the closed set of known model families."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}, expected one of {SOURCES}")
    return source


def as_utc(value: pd.Timestamp | object) -> pd.Timestamp:
    """Coerce a decision instant to a timezone-aware UTC timestamp.

    Rejecting naive datetimes is deliberate: comparing a naive timestamp with
    the stored UTC ones would silently leak or drop rows depending on the
    machine's timezone.
    """
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError(f"issued_at must be timezone-aware, got naive {value!r}")
    return stamp.tz_convert("UTC")


def visible_rows(
    history: pd.DataFrame,
    product: str,
    variable: str,
    issued_at: pd.Timestamp | object,
) -> pd.DataFrame:
    """Rows of ``history`` a forecaster is allowed to see, oldest first.

    Returns a frame with ``week_start``, ``issued_at`` and ``value`` columns.
    Raises if the result is empty: a forecaster with no history has nothing to
    say, and silently returning a guess would hide that.
    """
    check_variable(variable)
    as_of = as_utc(issued_at)

    rows = history.loc[history["product"] == product]
    rows = rows.loc[rows["issued_at"] <= as_of]
    if rows.empty:
        raise ValueError(f"no history for {product!r} at or before {as_of.isoformat()}")

    out = pd.DataFrame(
        {
            "week_start": rows["week_start"].to_numpy(),
            "issued_at": rows["issued_at"].to_numpy(),
            "value": rows[truth_column(variable)].to_numpy(dtype=float),
        }
    )
    return out.sort_values("week_start", ignore_index=True)


def target_weeks(last_week: date, horizon_weeks: int) -> list[date]:
    """The ``horizon_weeks`` week starts following ``last_week``."""
    check_horizon(horizon_weeks)
    return [last_week + WEEK * step for step in range(1, horizon_weeks + 1)]


def log_sigma(values: np.ndarray, horizon_weeks: int) -> float:
    """Volatility of the log value over ``horizon_weeks``.

    Measured as the standard deviation of weekly log changes of the observed
    series, scaled by the square root of the horizon. Reading it as a random
    walk is an assumption, but a conservative one: it widens the interval with
    the horizon instead of pretending the far weeks are as certain as the near
    ones.

    This is the *shape* of the band a model with no calibration would emit. The
    residual calibrator in ``quantiles.py`` is what replaces it in the default
    configuration; see that module for why a gaussian sigma alone is not
    allowed to produce the published quantiles.
    """
    series = np.asarray(values, dtype=float)
    series = series[series > 0]
    if series.size < 3:
        return DEFAULT_LOG_SIGMA * np.sqrt(horizon_weeks)

    weekly = np.diff(np.log(series))
    step_sigma = float(np.std(weekly, ddof=1)) if weekly.size > 1 else DEFAULT_LOG_SIGMA
    if not np.isfinite(step_sigma) or step_sigma <= 0.0:
        step_sigma = DEFAULT_LOG_SIGMA
    return step_sigma * float(np.sqrt(horizon_weeks))


def enforce_band(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> pd.DataFrame:
    """Force the three quantiles into a valid, positive band.

    Two repairs, both applied to the *column* rather than to each row, so the
    ordering cannot be broken by acting row by row:

    * monotonicity — sort the three values of each row, which maps a crossed
      triple onto its nearest valid neighbour;
    * positivity — floor the lower bound, then push the median and the upper
      bound up with it.

    Doing this in one place means the ``p10 <= p50 <= p90`` test can be written
    against every client without each client having to remember the rule.
    """
    p10 = np.asarray(p10, dtype=float)
    p50 = np.asarray(p50, dtype=float)
    p90 = np.asarray(p90, dtype=float)
    if not (p10.shape == p50.shape == p90.shape):
        raise ValueError(
            f"quantile arrays must have the same shape, got {p10.shape}, "
            f"{p50.shape}, {p90.shape}"
        )

    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    p10, p50, p90 = stacked[0], stacked[1], stacked[2]

    # Floor the lower bound and drag the others up with it: raising only p10
    # above p50 would re-introduce the crossing this function exists to remove.
    too_low = p10 < POSITIVITY_FLOOR
    p90 = np.where(too_low, p90 + (POSITIVITY_FLOOR - p10), p90)
    p50 = np.where(too_low, p50 + (POSITIVITY_FLOOR - p10), p50)
    p10 = np.where(too_low, POSITIVITY_FLOOR, p10)

    return pd.DataFrame({"p10": p10, "p50": p50, "p90": p90})


def make_forecast_frame(
    weeks: list[date],
    centre: np.ndarray,
    sigma: np.ndarray | float,
    *,
    product: str,
    variable: str,
    issued_at: pd.Timestamp | object,
    source: str,
    model_size: str = "",
) -> pd.DataFrame:
    """Assemble a 9-column forecast frame from a median and a log-space spread.

    Quantiles are read off a log-normal band: ``p50 * exp(-+z * sigma)``. Both
    predicted variables are strictly positive, so a multiplicative band is the
    natural choice and cannot produce a negative price or demand.

    This produces the band a model emits *natively*. Under the default
    ``QUANTILE_METHOD=residuals``, ``quantiles.resolve`` replaces it with a
    residual-calibrated one before the frame leaves the client.
    """
    check_variable(variable)
    check_source(source)
    centre = np.asarray(centre, dtype=float)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), centre.shape)
    if not (len(weeks) == centre.size == sigma.size):
        raise ValueError("weeks, centre and sigma must have the same length")

    band = enforce_band(
        centre * np.exp(-_Z80 * sigma),
        centre,
        centre * np.exp(_Z80 * sigma),
    )
    band.insert(0, "target_week", list(weeks))
    band.insert(0, "model_size", str(model_size))
    band.insert(0, "source", source)
    band.insert(0, "issued_at", as_utc(issued_at))
    band.insert(0, "variable", variable)
    band.insert(0, "product", product)
    return band.loc[:, list(FORECAST_COLUMNS)]


def validate_forecast_frame(frame: pd.DataFrame, horizon_weeks: int) -> pd.DataFrame:
    """Check a forecaster honoured the contract, and normalise dtypes.

    Two shapes are accepted. A frame carrying only ``CORE_COLUMNS`` is what the
    engine needs and what the team's own clients return; a frame carrying the
    full ``FORECAST_COLUMNS`` is what this module produces. What comes back has
    the columns that went in, in contract order. Metadata is validated when it is
    present and never invented when it is not -- filling ``source`` with a guess
    here would let a mislabelled model reach a report.

    Raises instead of repairing: a client that returns the wrong shape, a crossed
    quantile or a target week already in the past has a bug, and silently fixing
    it would let the bug reach a report.
    """
    missing_core = [c for c in CORE_COLUMNS if c not in frame.columns]
    if missing_core:
        raise ValueError(f"forecast frame missing columns {missing_core}")
    if len(frame) != horizon_weeks:
        raise ValueError(
            f"forecast frame has {len(frame)} rows, expected {horizon_weeks}"
        )

    present = [c for c in FORECAST_COLUMNS if c in frame.columns]
    out = frame.loc[:, present].copy()

    for column in ("p10", "p50", "p90"):
        out[column] = out[column].astype(float)
    out["target_week"] = pd.to_datetime(out["target_week"]).dt.date

    if "product" in out:
        out["product"] = out["product"].astype(str)
    if "model_size" in out:
        out["model_size"] = out["model_size"].fillna("").astype(str)
    if "variable" in out:
        out["variable"] = out["variable"].astype(str)
    if "issued_at" in out:
        out["issued_at"] = pd.to_datetime(out["issued_at"], utc=True)
    if "source" in out:
        out["source"] = out["source"].astype(str)
        unknown = sorted(set(out["source"]) - set(SOURCES))
        if unknown:
            raise ValueError(f"unknown source {unknown}, expected one of {SOURCES}")

    if out["target_week"].isna().any():
        raise ValueError("forecast frame has a missing target_week")
    if (out["p10"] > out["p50"]).any() or (out["p50"] > out["p90"]).any():
        raise ValueError("forecast quantiles must satisfy p10 <= p50 <= p90")
    if (out["p10"] <= 0).any():
        raise ValueError("forecast quantiles must be strictly positive")

    targets = list(out["target_week"])
    if targets != sorted(targets):
        raise ValueError("forecast target weeks must be sorted, oldest first")
    if len(set(targets)) != len(targets):
        raise ValueError("forecast target weeks must be unique")

    # The leakage guard at the frame level. A target week that has already
    # finished is a fact, not a forecast: the client could have read its actual.
    # The week containing the decision instant is allowed, because it has not
    # finished yet -- a client fed by a lagging export legitimately forecasts it,
    # and the team's Timestral client forecasts from the last week it has seen.
    if "issued_at" in out:
        decision_days = out["issued_at"].dt.date
        week_starts = [
            day - timedelta(days=day.weekday()) for day in decision_days
        ]
        if any(target < start for target, start in zip(targets, week_starts, strict=True)):
            raise ValueError(
                "forecast target weeks must not precede the decision week; "
                "a target in a finished week is an observation, not a forecast"
            )
    return out.reset_index(drop=True)


def enrich_frame(
    frame: pd.DataFrame,
    *,
    product: str,
    variable: str,
    issued_at: pd.Timestamp | object,
    source: str,
    model_size: str = "",
) -> pd.DataFrame:
    """Add the metadata columns to a core frame, keeping its numbers untouched.

    This is the step that turns a teammate's four-column answer into this
    module's nine-column one. It exists as a named function rather than as a flag
    on the client because the metadata is *known by the caller*, not by the model:
    the adapter wrapping someone else's client is the only place that can say
    "these numbers came from Timestral, issued at this instant".

    Numbers are copied, never recomputed, so the model that produced them stays
    accountable for them.
    """
    check_variable(variable)
    missing_core = [c for c in CORE_COLUMNS if c not in frame.columns]
    if missing_core:
        raise ValueError(f"cannot enrich a frame missing columns {missing_core}")

    out = frame.loc[:, list(CORE_COLUMNS)].copy()
    out.insert(0, "model_size", str(model_size))
    out.insert(0, "source", source)
    out.insert(0, "issued_at", as_utc(issued_at))
    out.insert(0, "variable", variable)
    out.insert(0, "product", product)
    return out.loc[:, list(FORECAST_COLUMNS)]


def points_from_frame(frame: pd.DataFrame) -> list[ForecastPoint]:
    """Turn a validated frame into ``ForecastPoint`` objects."""
    return [
        ForecastPoint(
            product=row.product,
            variable=row.variable,
            issued_at=pd.Timestamp(row.issued_at),
            target_week=row.target_week,
            source=row.source,
            model_size=row.model_size,
            p10=float(row.p10),
            p50=float(row.p50),
            p90=float(row.p90),
        )
        for row in frame.itertuples(index=False)
    ]


def frame_from_points(points: list[ForecastPoint]) -> pd.DataFrame:
    """Turn ``ForecastPoint`` objects into a frame, in contract column order."""
    if not points:
        raise ValueError("cannot build a forecast frame from an empty point list")
    rows = [
        {
            "product": point.product,
            "variable": point.variable,
            "issued_at": point.issued_at,
            "target_week": point.target_week,
            "source": point.source,
            "model_size": point.model_size,
            "p10": point.p10,
            "p50": point.p50,
            "p90": point.p90,
        }
        for point in points
    ]
    return pd.DataFrame(rows).loc[:, list(FORECAST_COLUMNS)]
