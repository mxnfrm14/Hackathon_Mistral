"""Forecast scoring: MAE, pinball loss and interval coverage.

The three metrics answer different questions, and the report needs all of them:

* MAE on P50 — how far the central guess is, in kg or €/kg.
* Pinball loss at q in {0.1, 0.5, 0.9} — the proper scoring rule for quantiles.
  It punishes a wrong quantile in the direction it was wrong: an over-confident
  P10 that sits above the outcome costs more than a conservative one.
* P10–P90 coverage — whether the interval means what it says. A nominal 80 %
  interval that covers 45 % of outcomes is lying, whatever its MAE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ration.config import VARIABLES, truth_column
from ration.forecast.base import QUANTILES, ForecastClient, as_utc, validate_forecast_frame


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error between two equally shaped arrays."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(f"shape mismatch: {actual.shape} vs {predicted.shape}")
    if actual.size == 0:
        raise ValueError("cannot score an empty sample")
    return float(np.mean(np.abs(actual - predicted)))


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, quantile: float) -> float:
    """Mean pinball (quantile) loss at ``quantile``.

    For q = 0.5 this is half the MAE. For q = 0.1 an outcome above the 10th
    percentile costs 0.1 of the gap; an outcome below it costs 0.9 of the gap.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(f"shape mismatch: {actual.shape} vs {predicted.shape}")
    if actual.size == 0:
        raise ValueError("cannot score an empty sample")

    gap = actual - predicted
    return float(np.mean(np.maximum(quantile * gap, (quantile - 1.0) * gap)))


def interval_coverage(
    actual: np.ndarray, p10: np.ndarray, p90: np.ndarray
) -> float:
    """Share of outcomes inside ``[p10, p90]``. Should be near 0.8."""
    actual = np.asarray(actual, dtype=float)
    p10 = np.asarray(p10, dtype=float)
    p90 = np.asarray(p90, dtype=float)
    if not (actual.shape == p10.shape == p90.shape):
        raise ValueError("shape mismatch")
    if actual.size == 0:
        raise ValueError("cannot score an empty sample")
    return float(np.mean((actual >= p10) & (actual <= p90)))


@dataclass(frozen=True)
class ScoreRow:
    """One line of the forecast scoreboard."""

    model: str
    product: str
    variable: str
    mae: float
    pinball_p10: float
    pinball_p50: float
    pinball_p90: float
    coverage: float
    n_scored: int


def score_predictions(scored: pd.DataFrame) -> pd.DataFrame:
    """Turn a long frame of predictions into per-model/product metrics.

    ``scored`` needs the columns ``model, product, variable, horizon_weeks,
    actual, p10, p50, p90``.
    """
    required = ("model", "product", "variable", "horizon_weeks", "actual", "p10", "p50", "p90")
    missing = [c for c in required if c not in scored.columns]
    if missing:
        raise ValueError(f"scored frame missing columns {missing}")
    if scored.empty:
        raise ValueError("nothing to score")

    rows = []
    for keys, group in scored.groupby(["model", "product", "variable"], sort=True):
        model, product, variable = keys
        actual = group["actual"].to_numpy(dtype=float)
        rows.append(
            ScoreRow(
                model=str(model),
                product=str(product),
                variable=str(variable),
                mae=mae(actual, group["p50"].to_numpy(dtype=float)),
                pinball_p10=pinball_loss(actual, group["p10"].to_numpy(dtype=float), 0.1),
                pinball_p50=pinball_loss(actual, group["p50"].to_numpy(dtype=float), 0.5),
                pinball_p90=pinball_loss(actual, group["p90"].to_numpy(dtype=float), 0.9),
                coverage=interval_coverage(
                    actual,
                    group["p10"].to_numpy(dtype=float),
                    group["p90"].to_numpy(dtype=float),
                ),
                n_scored=len(group),
            )
        )
    return pd.DataFrame([row.__dict__ for row in rows])


def collect_predictions(
    clients: list[ForecastClient],
    truth: pd.DataFrame,
    origin_weeks: list[object],
    products: list[str],
    variables: list[str],
    horizon_weeks: int = 8,
) -> pd.DataFrame:
    """Run every client at every origin week and record predictions + outcomes.

    The outcome is read from ``truth``, which here stands in for the realised
    future. That is correct for *scoring* — you cannot score a forecast without
    the outcome — and it is why this function lives in the evaluation module
    and not in the strategy path.
    """
    if horizon_weeks < 1:
        raise ValueError(f"horizon_weeks must be >= 1, got {horizon_weeks}")

    actual_by_key = {
        (str(row.product), row.week_start): {
            variable: float(getattr(row, truth_column(variable)))
            for variable in VARIABLES
        }
        for row in truth.itertuples(index=False)
    }

    records: list[dict[str, object]] = []
    for client in clients:
        for product in products:
            for variable in variables:
                for origin in origin_weeks:
                    as_of = as_utc(origin)
                    frame = validate_forecast_frame(
                        client.forecast(product, variable, as_of, horizon_weeks),
                        horizon_weeks,
                    )
                    for step, row in enumerate(frame.itertuples(index=False), start=1):
                        outcome = actual_by_key.get((product, row.target_week))
                        if outcome is None:
                            continue
                        records.append(
                            {
                                "model": client.name,
                                "product": product,
                                "variable": variable,
                                "as_of": as_of,
                                "horizon_weeks": step,
                                "target_week": row.target_week,
                                "actual": outcome[variable],
                                "p10": float(row.p10),
                                "p50": float(row.p50),
                                "p90": float(row.p90),
                            }
                        )

    if not records:
        raise ValueError("no predictions could be scored: check origin weeks and horizon")
    return pd.DataFrame.from_records(records)


def quantile_columns() -> dict[float, str]:
    """Map each quantile to its column name, for report tables."""
    return {quantile: f"p{int(round(quantile * 100))}" for quantile in QUANTILES}
