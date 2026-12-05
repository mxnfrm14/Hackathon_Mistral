"""Reference forecasters. Deliberately dumb: they set the floor the real model
has to beat, and they double as evidence that the forecast interface works for
more than one implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass
class PersistenceClient:
    """Last observed value, held flat to the horizon.

    Quantiles widen with the square root of the horizon, using the historical
    volatility of weekly log changes.
    """

    history: pd.DataFrame
    name: str = "persistence"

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

        last_value = float(rows["value"].iloc[-1])
        sigma = np.array(
            [
                log_sigma(rows["value"].to_numpy(), step)
                for step in range(1, horizon_weeks + 1)
            ]
        )
        weeks = target_weeks(rows["week_start"].iloc[-1], horizon_weeks)
        frame = make_forecast_frame(weeks, np.full(horizon_weeks, last_value), sigma)
        return validate_forecast_frame(frame, horizon_weeks)


@dataclass
class SeasonalNaiveClient:
    """Same week one year earlier.

    This is the seasonal shape a shopkeeper carries in their head, and it is a
    surprisingly hard baseline for fresh produce.
    """

    history: pd.DataFrame
    name: str = "seasonal_naive"
    season_weeks: int = 52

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

        known = dict(zip(rows["week_start"], rows["value"].to_numpy(), strict=True))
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
            [
                log_sigma(rows["value"].to_numpy(), step)
                for step in range(1, horizon_weeks + 1)
            ]
        )
        frame = make_forecast_frame(weeks, np.array(centres), sigma)
        return validate_forecast_frame(frame, horizon_weeks)


@dataclass
class SpotClient:
    """Current price, extended forward.

    The "just assume today's price continues" view a buyer defaults to. It is
    only meaningful for the purchase price; ask it for demand and you get a
    flat line, which is the honest answer for a price-only model.
    """

    history: pd.DataFrame
    name: str = "spot"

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

        spot = float(rows["value"].iloc[-1])
        # A spot price carries no information about the future, so the band is
        # wide and constant instead of shrinking with a measured volatility.
        sigma = np.full(horizon_weeks, 0.10 * np.sqrt(np.arange(1, horizon_weeks + 1)))
        weeks = target_weeks(rows["week_start"].iloc[-1], horizon_weeks)
        frame = make_forecast_frame(weeks, np.full(horizon_weeks, spot), sigma)
        return validate_forecast_frame(frame, horizon_weeks)
