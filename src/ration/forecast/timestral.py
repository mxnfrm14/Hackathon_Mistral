"""Timestral forecaster, served by the team's API.

The server is found through TIMESTRAL_BASE_URL (comma-separated, tried in order). By
default: http://localhost:8000 (same machine once deployed), then the public
https://timestral.soqabee.fr.

API contract, read from the server's /openapi.json and checked by hand on 2026-12-05:

    GET  /health   -> {"status": "ok", "model": "mistralai/Timestral-209M"}
    POST /forecast {"values": [float | null, ...] or [[...], ...],          (T >= 2)
                    "prediction_length": int,
                    "known_covariates": [[float] * (T + h)] * C}         (optional)
                -> {"quantile_levels": [0.01, 0.05, ..., 0.99],          (21 levels)
                    "median":    [[h values]] * B,                         one row per series
                    "quantiles": [[[21 values] * h]] * B}

`null` marks a missing week. A 2D `values` (B, T) is a batch of independent series of equal
length; the same `known_covariates` apply to every series. Bad shapes return 422.
Server: `timestral` 1.0.0 behind /opt/timestral/app.py on the API VM (extended 2026-12-05 to
return the whole batch and accept known covariates). `clip_nonnegative=True` by default:
forecasts of a non-negative history are clipped at 0.

Known covariates are the event calendar (`ration.events`): fully known in advance, so they
cover the forecast weeks without leakage.

Anti-leakage: only rows with `issued_at <= decision instant` are sent, through the same
`visible_rows` filter as the baselines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import httpx
import numpy as np
import pandas as pd

from ration.config import get_settings
from ration.events import EVENT_NAMES, weekly_event_features
from ration.forecast.base import (
    WEEK,
    as_utc,
    check_horizon,
    check_variable,
    target_weeks,
    validate_forecast_frame,
    visible_rows,
)
from ration.observability.tracing import span

MODEL_SIZE = "209M"
_WANTED = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


@dataclass(frozen=True)
class TimestralResult:
    """Raw answer for one series: `quantiles[step][level]`."""

    quantile_levels: tuple[float, ...]
    median: list[float]
    quantiles: list[list[float]]

    def quantile(self, level: float) -> list[float]:
        """Forecast path at one of the served quantile levels."""
        idx = next((i for i, q in enumerate(self.quantile_levels) if abs(q - level) < 1e-9), None)
        if idx is None:
            raise ValueError(f"level {level} not served; available: {self.quantile_levels}")
        return [step[idx] for step in self.quantiles]


class TimestralError(RuntimeError):
    """The Timestral API refused the request or answered something unexpected."""


def resolve_base_url(candidates: tuple[str, ...], probe_timeout_s: float = 2.0) -> str:
    """First candidate whose /health answers "ok" (localhost when co-hosted, else public)."""
    errors = []
    for url in candidates:
        try:
            r = httpx.get(f"{url.rstrip('/')}/health", timeout=probe_timeout_s)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return url.rstrip("/")
            errors.append(f"{url}: HTTP {r.status_code}")
        except (httpx.HTTPError, ValueError) as exc:
            errors.append(f"{url}: {type(exc).__name__}")
    raise TimestralError(f"no Timestral API reachable ({'; '.join(errors)})")


@lru_cache(maxsize=1)
def get_http() -> httpx.Client:
    """Shared client on the first reachable TIMESTRAL_BASE_URL candidate."""
    s = get_settings()
    base_url = resolve_base_url(s.timestral_base_urls)
    return httpx.Client(base_url=base_url, timeout=s.timestral_timeout_s)


def health(http: httpx.Client | None = None) -> dict:
    response = (http or get_http()).get("/health")
    response.raise_for_status()
    return response.json()


def forecast_series(
    values: list[float | None],
    prediction_length: int,
    known_covariates: list[list[float]] | None = None,
    http: httpx.Client | None = None,
) -> TimestralResult:
    """Forecast one series. `None` marks a missing point. Needs at least 2 points.

    `known_covariates`: one row per covariate, each `len(values) + prediction_length` long.
    """
    if len(values) < 2:
        raise ValueError(f"Timestral needs at least 2 points, got {len(values)}")
    check_horizon(prediction_length)
    payload: dict = {"values": values, "prediction_length": prediction_length}
    if known_covariates is not None:
        expected = len(values) + prediction_length
        bad = [len(row) for row in known_covariates if len(row) != expected]
        if bad:
            raise ValueError(f"each covariate row needs {expected} values, got {bad}")
        payload["known_covariates"] = known_covariates
    with span(
        "timestral.forecast",
        as_type="tool",
        input={
            "n_points": len(values),
            "prediction_length": prediction_length,
            "n_covariates": len(known_covariates or []),
        },
        metadata={"model_size": MODEL_SIZE},
    ) as obs:
        response = (http or get_http()).post("/forecast", json=payload)
        if response.status_code != 200:
            raise TimestralError(f"HTTP {response.status_code}: {response.text[:300]}")
        body = response.json()
        try:
            result = TimestralResult(
                quantile_levels=tuple(body["quantile_levels"]),
                median=list(body["median"][0]),
                quantiles=[list(step) for step in body["quantiles"][0]],
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise TimestralError(f"unexpected response shape: {str(body)[:300]}") from exc
        if len(result.median) != prediction_length:
            raise TimestralError(f"asked {prediction_length} steps, got {len(result.median)}")
        if obs is not None:
            obs.update(output={"median": result.median})
        return result


def weekly_values(rows: pd.DataFrame) -> list[float | None]:
    """Visible rows as a gap-free weekly series, with `None` for missing weeks.

    A week published twice (a revision) keeps its latest `issued_at`. A week that is not on
    the 7-day grid of the first one is an error: it would silently become a missing value.
    """
    if "issued_at" in rows.columns:
        rows = rows.sort_values("issued_at", kind="stable")
    rows = rows.drop_duplicates("week_start", keep="last").sort_values("week_start")
    weeks = pd.to_datetime(rows["week_start"])
    off_grid = weeks[((weeks - weeks.min()).dt.days % 7) != 0]
    if len(off_grid):
        raise ValueError(
            f"week_start values are not 7 days apart (e.g. {off_grid.iloc[0].date()}): "
            "align every row on the same weekday"
        )
    full = pd.date_range(weeks.min(), weeks.max(), freq=pd.Timedelta(WEEK))
    series = pd.Series(rows["value"].to_numpy(dtype=float), index=weeks).reindex(full)
    return [None if np.isnan(v) else float(v) for v in series.to_numpy()]


def event_covariates(first_week: object, n_history: int, horizon_weeks: int) -> list[list[float]]:
    """Event calendar rows (C, T + h) for the weeks starting at `first_week`."""
    start = pd.Timestamp(first_week)
    weeks = [(start + WEEK * i).date() for i in range(n_history + horizon_weeks)]
    features = weekly_event_features(weeks)
    return [features[name].tolist() for name in EVENT_NAMES]


@dataclass
class TimestralForecastClient:
    """`ForecastClient` backed by the Timestral API. Same contract as the baselines.

    With `use_events=True` (default) the event calendar is sent as known covariates, and
    the client is named "timestral_events" so backtests can compare both variants.
    """

    history: pd.DataFrame
    use_events: bool = True
    name: str = ""
    model_size: str = MODEL_SIZE
    http: httpx.Client | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.name:
            self.name = "timestral_events" if self.use_events else "timestral"

    def forecast(
        self,
        product: str,
        variable: str,
        issued_at: pd.Timestamp | object,
        horizon_weeks: int = 8,
    ) -> pd.DataFrame:
        check_variable(variable)
        check_horizon(horizon_weeks)
        as_of = as_utc(issued_at)
        rows = visible_rows(self.history, product, variable, as_of)

        values = weekly_values(rows)
        covariates = (
            event_covariates(rows["week_start"].iloc[0], len(values), horizon_weeks)
            if self.use_events
            else None
        )
        result = forecast_series(values, horizon_weeks, covariates, http=self.http)
        frame = pd.DataFrame(
            {
                "target_week": target_weeks(rows["week_start"].iloc[-1], horizon_weeks),
                **{col: result.quantile(level) for col, level in _WANTED.items()},
            }
        )
        return validate_forecast_frame(frame, horizon_weeks)
