"""Step 0 of the round: forecast every series once, before any agent runs.

One Timestral call per series (sales per product, usage and price per ingredient), with
the event calendar as known covariates. Every agent reads the same `ForecastSet`, so the
agents evaluate the forecasts, they never produce them.

Anti-leakage: the input is `VisibleData`, which only holds rows with issued_at <= as_of.
Each forecast is stamped with that `issued_at` and the model size.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

import httpx
import pandas as pd

from ration.forecast.base import WEEK
from ration.forecast.timestral import (
    MODEL_SIZE,
    TimestralError,
    event_covariates,
    forecast_series,
    weekly_values,
)
from ration.observability.tracing import span

from .data import SERIES_KINDS, VisibleData

HORIZON_WEEKS = 8  # brainstorm [Décidé]: 8 weeks maximum
MIN_HISTORY_WEEKS = 8
MAX_STALE_WEEKS = 13  # same limit as round 1 (`series.is_stale`)

# (values, horizon, covariates or None) -> {"p10": [...], "p50": [...], "p90": [...]}
SeriesForecaster = Callable[[list[float | None], int, list[list[float]] | None], dict]


def timestral_forecaster(
    values: list[float | None], horizon: int, covariates: list[list[float]] | None
) -> dict:
    result = forecast_series(values, horizon, covariates)
    return {"p10": result.quantile(0.1), "p50": result.quantile(0.5), "p90": result.quantile(0.9)}


@dataclass
class ForecastSeries:
    kind: str
    item: str
    issued_at: pd.Timestamp
    model: str
    model_size: str
    last_actual_week: date
    actuals: list[dict]  # last weeks of measured data, {"week_start", "value"}
    points: list[dict]  # {"week", "target_week", "p10", "p50", "p90"}

    def p(self, q: str) -> list[float]:
        return [pt[q] for pt in self.points]

    def to_dict(self, actual_weeks: int = 12) -> dict:
        return {
            "kind": self.kind,
            "item": self.item,
            "issued_at": self.issued_at.isoformat(),
            "model": self.model,
            "model_size": self.model_size,
            "last_actual_week": self.last_actual_week.isoformat(),
            "actuals": self.actuals[-actual_weeks:],
            "forecast": self.points,
        }


@dataclass
class ForecastSet:
    as_of: pd.Timestamp
    horizon_weeks: int
    series: dict[tuple[str, str], ForecastSeries] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    # "timestral_live": forecast in this round. "round1:<run_id>": read from round 1's store,
    # where only the series the round-1 agents asked for exist.
    source: str = "timestral_live"

    def get(self, kind: str, item: str) -> ForecastSeries | None:
        return self.series.get((kind, item))

    def to_dict(self) -> dict:
        return {
            "as_of": self.as_of.isoformat(),
            "horizon_weeks": self.horizon_weeks,
            "source": self.source,
            "series": [s.to_dict(actual_weeks=52) for s in self.series.values()],
            "errors": self.errors,
        }


def _forecast_one(
    view: VisibleData,
    kind: str,
    item: str,
    horizon: int,
    forecaster: SeriesForecaster,
    model: str,
    use_events: bool,
) -> ForecastSeries:
    rows = view.series(kind, item)
    if len(rows) < MIN_HISTORY_WEEKS:
        raise ValueError(f"only {len(rows)} visible weeks, need {MIN_HISTORY_WEEKS}")
    values = weekly_values(rows)
    first, last = rows["week_start"].iloc[0], rows["week_start"].iloc[-1]
    # Week 1 is always the decision week, for every series: data published with a lag (prices,
    # an incomplete last sales week) is forecast `gap` extra steps and those steps are dropped.
    # Without this, series would be paired week by week while covering different weeks.
    decision_day = view.as_of.date()
    decision_week = decision_day - timedelta(days=decision_day.weekday())
    gap = max(0, (decision_week - last).days // 7 - 1)
    if gap > MAX_STALE_WEEKS:
        raise ValueError(
            f"stale: last visible week is {last}, more than {MAX_STALE_WEEKS} weeks before "
            f"the decision week {decision_week}"
        )
    steps = gap + horizon
    covariates = event_covariates(first, len(values), steps) if use_events else None
    quantiles = forecaster(values, steps, covariates)
    short = [q for q in ("p10", "p50", "p90") if len(quantiles[q]) < steps]
    if short:
        raise ValueError(f"forecaster returned fewer than {steps} steps for {short}")
    points = []
    for h in range(horizon):
        raw = [float(quantiles[q][gap + h]) for q in ("p10", "p50", "p90")]
        if not all(math.isfinite(v) for v in raw):
            raise ValueError("forecaster returned a non-finite quantile")
        p10, p50, p90 = (max(0.0, v) for v in raw)
        p10, p90 = min(p10, p50), max(p90, p50)  # keep the band ordered
        points.append(
            {
                "week": h + 1,
                "lead_weeks": gap + h + 1,  # steps ahead of the last measured week
                "target_week": (last + WEEK * (gap + h + 1)).isoformat(),
                "p10": round(p10, 3),
                "p50": round(p50, 3),
                "p90": round(p90, 3),
            }
        )
    actuals = [
        {"week_start": w.isoformat(), "value": round(float(v), 3)}
        for w, v in zip(rows["week_start"], rows["value"], strict=True)
    ]
    return ForecastSeries(
        kind=kind,
        item=item,
        issued_at=view.as_of,
        model=model,
        model_size=MODEL_SIZE if forecaster is timestral_forecaster else "n/a",
        last_actual_week=last,
        actuals=actuals,
        points=points,
    )


def build_forecasts(
    view: VisibleData,
    horizon_weeks: int = HORIZON_WEEKS,
    forecaster: SeriesForecaster | None = None,
    model: str | None = None,
    use_events: bool = True,
) -> ForecastSet:
    """Forecast every (kind, item). A failing series is recorded in `errors`, not fatal."""
    if not 1 <= horizon_weeks <= HORIZON_WEEKS:
        raise ValueError(f"horizon_weeks must be in 1..{HORIZON_WEEKS}")
    forecaster = forecaster or timestral_forecaster
    model = model or ("timestral_events" if use_events else "timestral")
    out = ForecastSet(as_of=view.as_of, horizon_weeks=horizon_weeks)
    with span("forecasts.build", input={"as_of": view.as_of.isoformat()}) as obs:
        for kind in SERIES_KINDS:
            for item in view.items(kind):
                try:
                    out.series[(kind, item)] = _forecast_one(
                        view, kind, item, horizon_weeks, forecaster, model, use_events
                    )
                except (ValueError, TimestralError, httpx.HTTPError) as exc:
                    out.errors[f"{kind}:{item}"] = str(exc)
        if obs is not None:
            obs.update(output={"series": len(out.series), "errors": out.errors})
    return out
