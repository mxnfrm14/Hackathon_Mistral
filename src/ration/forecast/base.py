"""The forecast interface the engine talks to, plus its shared plumbing.

The engine never knows which forecaster it is using. It only knows this
protocol::

    forecast(product, variable, issued_at, horizon_weeks) -> DataFrame

where the returned frame has one row per target week and the columns
``target_week, p10, p50, p90``.

Two rules make the interface safe:

* a forecaster receives ``issued_at`` and must return nothing derived from a row
  published after it;
* the returned frame is self-contained. The engine reads it and nothing else,
  so a real model can replace a baseline without touching the engine.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from ration.config import VARIABLES, truth_column

# Quantiles every forecaster must produce.
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)

# Columns of a forecast frame, in order.
FORECAST_COLUMNS: tuple[str, ...] = ("target_week", "p10", "p50", "p90")

# A weekly row for week W is published on the Monday of W. Forecasts describe
# whole weeks, so a horizon of h means "the h weeks after the week containing
# issued_at".
WEEK = timedelta(weeks=1)

# Log-space standard deviation used when there is not enough history to measure
# volatility. Deliberately wide: a baseline should not look overconfident.
DEFAULT_LOG_SIGMA = 0.15

# Two-sided 80 % normal quantile factor, for q = 0.1 and q = 0.9.
_Z80 = 1.2815515655446004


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
        DataFrame with columns ``target_week, p10, p50, p90``: one row per
        target week, oldest first.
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
        raise ValueError(
            f"no history for {product!r} at or before {as_of.isoformat()}"
        )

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


def make_forecast_frame(
    weeks: list[date], centre: np.ndarray, sigma: np.ndarray | float
) -> pd.DataFrame:
    """Assemble a forecast frame from a median and a log-space spread.

    Quantiles are read off a log-normal band: ``p50 * exp(-+z * sigma)``. Both
    predicted variables are strictly positive, so a multiplicative band is the
    natural choice and cannot produce a negative price or demand.
    """
    centre = np.asarray(centre, dtype=float)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), centre.shape)
    if not (len(weeks) == centre.size == sigma.size):
        raise ValueError("weeks, centre and sigma must have the same length")

    return pd.DataFrame(
        {
            "target_week": list(weeks),
            "p10": centre * np.exp(-_Z80 * sigma),
            "p50": centre,
            "p90": centre * np.exp(_Z80 * sigma),
        }
    )


def validate_forecast_frame(frame: pd.DataFrame, horizon_weeks: int) -> pd.DataFrame:
    """Check a forecaster honoured the contract, and normalise dtypes."""
    missing = [c for c in FORECAST_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"forecast frame missing columns {missing}")
    if len(frame) != horizon_weeks:
        raise ValueError(
            f"forecast frame has {len(frame)} rows, expected {horizon_weeks}"
        )

    out = frame.loc[:, list(FORECAST_COLUMNS)].copy()
    for column in ("p10", "p50", "p90"):
        out[column] = out[column].astype(float)
    if (out["p10"] > out["p50"]).any() or (out["p50"] > out["p90"]).any():
        raise ValueError("forecast quantiles must satisfy p10 <= p50 <= p90")
    return out.reset_index(drop=True)
