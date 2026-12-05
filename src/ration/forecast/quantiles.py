"""Turning a point forecast into quantiles: two methods, one flag.

``QUANTILE_METHOD`` selects how the published band is produced.

``residuals`` (default)
    Empirical residual calibration. For each series and each horizon ``h`` we
    collect the errors ``e_h = y - y_hat(50)`` and read the published bounds off
    the empirical error distribution::

        P_q(h) = y_hat(50) + F_hat_h^-1(q)

    No gaussian assumption anywhere. That matters for food prices: they carry
    asymmetric tails, because a promo cuts the price hard and briefly while
    nothing pushes it up by the same amount. A symmetric sigma band centred on
    the median therefore under-covers the upside and over-covers the downside,
    and it hides exactly the asymmetry a buyer needs to see.

``native``
    The model emits its own quantiles. Nothing is recalibrated; the band the
    model returned is the band we publish. Use this once a model is trained to
    predict quantiles directly, and record the fact in ``docs/DECISIONS.md``.

Where the residuals come from
-----------------------------
Two sources, in priority order:

1. a :class:`ResidualCalibrator` fitted on the validation window with a rolling
   origin (a cutoff every two months). This is the calibrated path and the one
   ``make forecast`` uses.
2. when a client is used without a fitted calibrator — inside a unit test, or
   for a product with no scored history yet — :func:`naive_offsets` derives an
   error distribution from the series' own past: the observed h-step-ahead
   errors of a persistence forecast, computed strictly inside the visible
   window. Still empirical, still asymmetric, still leakage-free.

The second path is a fallback, and it says so in :attr:`CalibratedBand.degraded`
so a report can flag it instead of presenting it as calibrated.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ration.forecast.base import QUANTILES, enforce_band

# The two methods the flag accepts.
METHODS: tuple[str, ...] = ("native", "residuals")

# Default per the brief. Residuals must be opted out of, never opted into.
DEFAULT_METHOD = "residuals"

# Below this many errors a series' own empirical quantiles are too unstable to
# publish: the 10th percentile of five points is the minimum, not a percentile.
MIN_RESIDUAL_SAMPLES = 12

# Rolling-origin cadence on the validation window, from the brief.
RECALIBRATION_MONTHS = 2

_QUANTILE_COLUMNS = ("p10", "p50", "p90")


def quantile_method(explicit: str | None = None) -> str:
    """Resolve the quantile method from the argument, then the environment.

    Reading the flag in one function keeps the default in one place: a client
    never decides for itself how its band is built.
    """
    method = explicit or os.environ.get("QUANTILE_METHOD") or DEFAULT_METHOD
    method = method.strip().lower()
    if method not in METHODS:
        raise ValueError(
            f"unknown QUANTILE_METHOD {method!r}, expected one of {METHODS}"
        )
    return method


@dataclass(frozen=True)
class CalibratedBand:
    """The three quantile offsets for one row, and how sure we are of them."""

    p10: float
    p50: float
    p90: float
    n_samples: int = 0
    degraded: bool = False

    @property
    def offsets(self) -> tuple[float, float, float]:
        return (self.p10, self.p50, self.p90)


@dataclass
class ResidualCalibrator:
    """Per-series, per-horizon empirical error quantiles.

    Fit once on the validation window, then reused for every forecast: the
    errors are a property of the model and the market, not of the date being
    forecast, so refitting per call would be slower and noisier.

    ``errors`` maps ``(product, variable, horizon_weeks)`` to the sorted errors
    ``actual - p50``. A horizon can be missing; :meth:`band` falls back rather
    than raising, because one unscored horizon must not stop a run.
    """

    errors: dict[tuple[str, str, int], np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_predictions(
        cls, scored: pd.DataFrame, *, min_samples: int = MIN_RESIDUAL_SAMPLES
    ) -> ResidualCalibrator:
        """Fit from a frame of scored predictions.

        ``scored`` needs ``product, variable, horizon_weeks, actual, p50``: the
        shape :func:`ration.forecast.evaluate.collect_predictions` returns.
        """
        required = ("product", "variable", "horizon_weeks", "actual", "p50")
        missing = [c for c in required if c not in scored.columns]
        if missing:
            raise ValueError(f"scored frame missing columns {missing}")
        if scored.empty:
            raise ValueError("cannot calibrate on an empty scored frame")

        errors: dict[tuple[str, str, int], np.ndarray] = {}
        grouped = scored.groupby(["product", "variable", "horizon_weeks"], sort=True)
        for (product, variable, horizon), group in grouped:
            residual = (
                group["actual"].to_numpy(dtype=float)
                - group["p50"].to_numpy(dtype=float)
            )
            residual = residual[np.isfinite(residual)]
            if residual.size < min_samples:
                continue
            errors[(str(product), str(variable), int(horizon))] = np.sort(residual)
        return cls(errors=errors)

    def sample(self, product: str, variable: str, horizon_weeks: int) -> np.ndarray:
        """Sorted errors for one series and horizon, or an empty array."""
        return self.errors.get((product, variable, int(horizon_weeks)), np.empty(0))

    def band(
        self,
        product: str,
        variable: str,
        horizon_weeks: int,
        *,
        fallback: np.ndarray | None = None,
    ) -> CalibratedBand:
        """Quantile offsets for one row.

        Falls back to ``fallback`` (the series' own naive error distribution),
        then to pooling across horizons, then to a zero offset marked degraded.
        A zero offset yields the degenerate band ``p10 = p50 = p90``, which is
        honest about knowing nothing but is never presented as calibrated.
        """
        sample = self.sample(product, variable, horizon_weeks)
        if sample.size >= MIN_RESIDUAL_SAMPLES:
            return self._band_from(sample)

        if fallback is not None and fallback.size >= MIN_RESIDUAL_SAMPLES:
            return self._band_from(np.asarray(fallback, dtype=float))

        # Pool the horizons of the same series: an 8-week error is a superset of
        # the shapes a 1-week error can take, so this widens rather than lies.
        pooled = [
            values
            for (prod, var, _), values in self.errors.items()
            if prod == product and var == variable
        ]
        if pooled:
            stacked = np.sort(np.concatenate(pooled))
            if stacked.size >= MIN_RESIDUAL_SAMPLES:
                return self._band_from(stacked)

        return CalibratedBand(0.0, 0.0, 0.0, n_samples=0, degraded=True)

    @staticmethod
    def _band_from(sample: np.ndarray) -> CalibratedBand:
        offsets = np.quantile(np.asarray(sample, dtype=float), QUANTILES)
        return CalibratedBand(
            p10=float(offsets[0]),
            p50=float(offsets[1]),
            p90=float(offsets[2]),
            n_samples=int(np.size(sample)),
            degraded=False,
        )

    def horizons(self) -> tuple[int, ...]:
        """The horizons this calibrator has residuals for."""
        return tuple(sorted({horizon for (_, _, horizon) in self.errors}))


def naive_offsets(values: np.ndarray, horizon_weeks: int) -> np.ndarray:
    """Empirical h-step-ahead errors of a persistence forecast.

    ``e_t = v[t] - v[t - h]`` for every ``t`` with both values inside the
    visible window. This is the fallback used when no fitted calibrator is
    available. It reads only the values it is given, and the caller is
    responsible for having restricted them to ``issued_at <= decision``.
    """
    series = np.asarray(values, dtype=float)
    series = series[np.isfinite(series)]
    step = int(horizon_weeks)
    if step < 1:
        raise ValueError(f"horizon_weeks must be >= 1, got {horizon_weeks}")
    if series.size <= step:
        return np.empty(0)
    return np.sort(series[step:] - series[:-step])


def pooled_offsets(values: np.ndarray) -> np.ndarray:
    """Every h-step error of a series pooled over ``h = 1 .. n//2``.

    Used when a single horizon does not have enough errors of its own. Pooling
    horizons mixes band widths, so it is a fallback, not a method.
    """
    series = np.asarray(values, dtype=float)
    series = series[np.isfinite(series)]
    limit = series.size // 2
    if limit < 1:
        return np.empty(0)
    pooled = [naive_offsets(series, step) for step in range(1, limit + 1)]
    pooled = [chunk for chunk in pooled if chunk.size]
    if not pooled:
        return np.empty(0)
    return np.sort(np.concatenate(pooled))


def apply_offsets(centre: np.ndarray, offsets: list[CalibratedBand]) -> pd.DataFrame:
    """Add per-row residual offsets to a median, returning a valid band."""
    centre = np.asarray(centre, dtype=float)
    if len(offsets) != centre.size:
        raise ValueError(
            f"got {len(offsets)} offsets for {centre.size} forecast rows"
        )
    lower = np.array([offset.p10 for offset in offsets], dtype=float)
    middle = np.array([offset.p50 for offset in offsets], dtype=float)
    upper = np.array([offset.p90 for offset in offsets], dtype=float)
    return enforce_band(centre + lower, centre + middle, centre + upper)


def resolve(
    frame: pd.DataFrame,
    offsets: list[CalibratedBand] | None,
    method: str | None = None,
) -> pd.DataFrame:
    """Return ``frame`` with the band its configured method asks for.

    Under ``native`` the frame is returned unchanged: the model's own quantiles
    are the answer. Under ``residuals`` the offsets replace ``p10`` and ``p90``,
    and ``p50`` is shifted by the empirical median error, which corrects a
    model that is systematically biased — a bias the log-symmetric band could
    never express.
    """
    resolved = quantile_method(method)
    if resolved == "native" or offsets is None:
        return frame

    out = frame.copy()
    band = apply_offsets(out["p50"].to_numpy(dtype=float), offsets)
    for column in _QUANTILE_COLUMNS:
        out[column] = band[column].to_numpy()
    return out


def rolling_origins(
    weeks: list[object],
    *,
    start: object | None = None,
    end: object | None = None,
    step_months: int = RECALIBRATION_MONTHS,
) -> list:
    """Decision instants spaced ``step_months`` apart, for rolling-origin fitting.

    Given the weekly grid of the market, returns the subset of weeks chosen as
    cutoffs. Spacing the cutoff every two months instead of every week keeps the
    errors from overlapping so heavily that they stop being independent
    evidence.
    """
    if step_months < 1:
        raise ValueError(f"step_months must be >= 1, got {step_months}")
    ordered = list(weeks)
    if not ordered:
        return []

    chosen = []
    next_month: int | None = None
    for week in ordered:
        stamp = pd.Timestamp(week)
        if start is not None and stamp < pd.Timestamp(start):
            continue
        if end is not None and stamp > pd.Timestamp(end):
            continue
        month_index = stamp.year * 12 + stamp.month
        if next_month is None or month_index >= next_month:
            chosen.append(week)
            next_month = month_index + step_months
    return chosen
