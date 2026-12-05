"""An oracle forecaster: the generator's truth, plus noise.

This exists for one reason. When the real model is plugged in later, we need a
number to compare it against that is *better than any honest model can be*, to
prove the harness can detect quality at all. If a real model cannot beat this
stub, the stub is not the problem — the model is.

Two properties keep it honest as a yardstick:

* it is noisy, so it is beatable, and the noise is seeded and deterministic;
* it is labelled ``"stub"`` everywhere it appears, and it is never wired into
  ``make backtest``. A strategy that consumed it would be peeking at the future,
  which is exactly what the anti-leakage tests forbid.

It reads the full market frame on purpose. That is the violation, confined to a
class whose only job is to be a ceiling. ``Case C`` of the brief: when no
upstream client exists, this is what keeps the rest of the pipeline running, and
its quality floor is the number a real model has to clear.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ration.config import SEED, truth_column
from ration.forecast.base import (
    as_utc,
    check_horizon,
    check_variable,
    make_forecast_frame,
    target_weeks,
    validate_forecast_frame,
)

# Log-space noise at h = 1. Grows with the horizon, per the brief: a stub that
# looked equally confident eight weeks out would be an unrealistic ceiling.
BASE_NOISE_LOG_SIGMA = 0.02


@dataclass
class StubForecastClient:
    """Truth plus seeded multiplicative noise. A quality ceiling, not a model."""

    truth: pd.DataFrame | None = None
    noise_log_sigma: float | None = None
    seed: int = SEED
    name: str = "stub"

    _resolved: pd.DataFrame = field(init=False, repr=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        # Lazy by design: constructing the client must not touch the disk, so a
        # test can build one with an explicit frame and never load history.
        self._resolved = self.truth if self.truth is not None else pd.DataFrame()

    def _market(self) -> pd.DataFrame:
        if self._resolved is None or self._resolved.empty:
            from ration.forecast.history import load_history

            self._resolved = load_history()
        return self._resolved

    def sigma_at(self, horizon_weeks: int) -> float:
        """Noise at horizon ``h``: the base, scaled by the square root of h."""
        base = (
            self.noise_log_sigma
            if self.noise_log_sigma is not None
            else BASE_NOISE_LOG_SIGMA
        )
        return float(base * np.sqrt(horizon_weeks))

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
        market = self._market()

        # Only the product's own rows: a market-wide frame would otherwise let
        # one product's history define another's target weeks.
        rows = market.loc[market["product"] == product]
        rows = rows.sort_values("week_start", ignore_index=True)
        if rows.empty:
            raise ValueError(f"no truth rows for product {product!r}")

        last_week = rows.loc[rows["issued_at"] <= as_of, "week_start"]
        if last_week.empty:
            raise ValueError(f"no truth for {product!r} at or before {as_of.isoformat()}")
        weeks = target_weeks(last_week.iloc[-1], horizon_weeks)

        actual = dict(
            zip(
                rows["week_start"],
                rows[truth_column(variable)].to_numpy(dtype=float),
                strict=True,
            )
        )
        missing = [w for w in weeks if w not in actual]
        if missing:
            raise ValueError(
                f"{self.name}: truth ends before the horizon, missing {missing[0].isoformat()}"
            )
        centre = np.array([actual[w] for w in weeks], dtype=float)

        sigma = np.array([self.sigma_at(step) for step in range(1, horizon_weeks + 1)])

        # Deterministic per (product, variable, as_of, horizon): the same query
        # always returns the same numbers, so a rerun reproduces the report.
        rng = np.random.default_rng(
            [self.seed, _hash_key(product), _hash_key(variable), _hash_key(as_of.isoformat())]
        )
        noisy = centre * np.exp(rng.normal(0.0, 1.0, horizon_weeks) * sigma)
        frame = make_forecast_frame(
            weeks,
            noisy,
            sigma,
            product=product,
            variable=variable,
            issued_at=as_of,
            source=self.name,
        )
        return validate_forecast_frame(frame, horizon_weeks)


def _hash_key(text: str) -> int:
    """Stable small integer from a string, for seeding numpy.

    ``hash()`` is salted per process, so it cannot be used: the report would
    change between runs.
    """
    return sum((index + 1) * ord(char) for index, char in enumerate(text)) % 2**31
