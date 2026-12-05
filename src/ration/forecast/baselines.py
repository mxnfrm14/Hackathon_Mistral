"""Reference forecasters. Deliberately dumb: they set the floor the real model
has to beat, and they double as evidence that the forecast interface works for
more than one implementation.

All three share one shape: compute a median per horizon, hand it to
``make_forecast_frame`` for the native band, then let ``quantiles.resolve``
replace that band with residual-calibrated quantiles unless
``QUANTILE_METHOD=native`` says otherwise. Keeping the two steps separate means
the difference between "what the model thinks" and "what we publish" is one
call, not a branch inside every client.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ration.forecast.base import (
    as_utc,
    check_horizon,
    check_variable,
    log_sigma,
    make_forecast_frame,
    target_weeks,
    validate_forecast_frame,
    visible_rows,
)
from ration.forecast.quantiles import (
    CalibratedBand,
    ResidualCalibrator,
    naive_offsets,
    resolve,
)


def _offsets(
    calibrator: ResidualCalibrator,
    product: str,
    variable: str,
    values: np.ndarray,
    horizon_weeks: int,
) -> list[CalibratedBand]:
    """One residual band per horizon, falling back to the series' own errors.

    The fallback is the h-step persistence error measured inside the visible
    window, so even an uncalibrated baseline publishes an asymmetric empirical
    band rather than a gaussian one.
    """
    return [
        calibrator.band(
            product, variable, step, fallback=naive_offsets(values, step)
        )
        for step in range(1, horizon_weeks + 1)
    ]


def _finish(
    weeks: list,
    centre: np.ndarray,
    sigma: np.ndarray,
    offsets: list[CalibratedBand],
    *,
    product: str,
    variable: str,
    issued_at: pd.Timestamp,
    source: str,
    horizon_weeks: int,
    method: str | None,
) -> pd.DataFrame:
    frame = make_forecast_frame(
        weeks,
        centre,
        sigma,
        product=product,
        variable=variable,
        issued_at=issued_at,
        source=source,
    )
    frame = resolve(frame, offsets, method)
    return validate_forecast_frame(frame, horizon_weeks)


@dataclass
class PersistenceClient:
    """Last observed value, held flat to the horizon.

    The band widens with the square root of the horizon: under ``native`` from
    the historical volatility of weekly log changes, under ``residuals`` from
    the empirical distribution of the series' own h-step errors. The second is
    the default, because a promoted price has a fat left tail that a symmetric
    sigma cannot represent.
    """

    history: pd.DataFrame
    name: str = "persistence"
    calibrator: ResidualCalibrator = field(default_factory=ResidualCalibrator)
    method: str | None = None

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
        values = rows["value"].to_numpy(dtype=float)

        last_value = float(values[-1])
        sigma = np.array(
            [log_sigma(values, step) for step in range(1, horizon_weeks + 1)]
        )
        weeks = target_weeks(rows["week_start"].iloc[-1], horizon_weeks)
        return _finish(
            weeks,
            np.full(horizon_weeks, last_value),
            sigma,
            _offsets(self.calibrator, product, variable, values, horizon_weeks),
            product=product,
            variable=variable,
            issued_at=as_of,
            source=self.name,
            horizon_weeks=horizon_weeks,
            method=self.method,
        )


@dataclass
class SeasonalNaiveClient:
    """Same week one year earlier.

    This is the seasonal shape a shopkeeper carries in their head, and it is a
    surprisingly hard baseline for fresh produce.
    """

    history: pd.DataFrame
    name: str = "seasonal_naive"
    season_weeks: int = 52
    calibrator: ResidualCalibrator = field(default_factory=ResidualCalibrator)
    method: str | None = None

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
        values = rows["value"].to_numpy(dtype=float)

        known = dict(zip(rows["week_start"], values, strict=True))
        last_week = rows["week_start"].iloc[-1]
        weeks = target_weeks(last_week, horizon_weeks)

        centres = []
        for week in weeks:
            reference = week - pd.Timedelta(weeks=self.season_weeks)
            reference = reference.date() if hasattr(reference, "date") else reference
            if reference not in known:
                raise ValueError(
                    f"{self.name}: no observation for {reference.isoformat()} "
                    f"(needed to forecast {week.isoformat()})"
                )
            centres.append(float(known[reference]))

        sigma = np.array(
            [log_sigma(values, step) for step in range(1, horizon_weeks + 1)]
        )
        return _finish(
            weeks,
            np.array(centres),
            sigma,
            _offsets(self.calibrator, product, variable, values, horizon_weeks),
            product=product,
            variable=variable,
            issued_at=as_of,
            source=self.name,
            horizon_weeks=horizon_weeks,
            method=self.method,
        )


@dataclass
class SpotClient:
    """Current price, extended forward; current demand profile, from the calendar.

    The brief defines it as two different things depending on the variable, and
    the difference is not cosmetic:

    * **price** — the current value held flat. A spot price carries no
      information about next month, so the honest median is today's price.
    * **demand** — the mean of the same ISO week over the training window, not
      this week's value. Extending one week's demand flat would predict the
      April strawberry peak in November; averaging the calendar week is what a
      shopkeeper actually does with "the usual for this time of year".
    """

    history: pd.DataFrame
    name: str = "spot"
    train_end: object | None = None
    calibrator: ResidualCalibrator = field(default_factory=ResidualCalibrator)
    method: str | None = None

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
        values = rows["value"].to_numpy(dtype=float)

        weeks = target_weeks(rows["week_start"].iloc[-1], horizon_weeks)
        if variable == "demand_kg":
            centre = self._calendar_mean(rows, weeks)
        else:
            centre = np.full(horizon_weeks, float(values[-1]))

        # A spot view has no error model of its own, so the band comes from the
        # series' volatility and, under the default method, its measured errors.
        sigma = np.array(
            [log_sigma(values, step) for step in range(1, horizon_weeks + 1)]
        )
        return _finish(
            weeks,
            centre,
            sigma,
            _offsets(self.calibrator, product, variable, values, horizon_weeks),
            product=product,
            variable=variable,
            issued_at=as_of,
            source=self.name,
            horizon_weeks=horizon_weeks,
            method=self.method,
        )

    def _calendar_mean(self, rows: pd.DataFrame, weeks: list) -> np.ndarray:
        """Mean demand for each target's ISO week, over the training window.

        Restricted to ``train_end`` when the caller sets it, so the spot profile
        cannot be shaped by the validation or test slice.
        """
        window = rows
        if self.train_end is not None:
            cutoff = self.train_end
            cutoff = cutoff.date() if hasattr(cutoff, "date") else cutoff
            window = window.loc[window["week_start"] <= cutoff]
        if window.empty:
            # No training rows: fall back to everything visible. Still honest,
            # because everything visible is history the decision may use.
            window = rows

        iso_weeks = pd.to_datetime(window["week_start"]).dt.isocalendar().week
        by_week = window.assign(iso_week=iso_weeks.to_numpy()).groupby("iso_week")[
            "value"
        ].mean()

        overall = float(window["value"].mean())
        centre = []
        for week in weeks:
            iso = int(pd.Timestamp(week).isocalendar().week)
            centre.append(float(by_week.loc[iso]) if iso in by_week.index else overall)
        return np.array(centre)
