"""The strategy contract, and five implementations of it.

A strategy sees exactly one object, ``WeekContext``, and returns a ``Plan``.
Nothing else is reachable from ``decide``, which is the whole point: the engine
can swap strategies, and the anti-leakage test can inspect what was handed over.

A ``Purchase`` is placed in a given week and arrives ``lag_weeks`` later::

    Purchase(week=w, kg=10)   # pay in week w, stock becomes usable in w + lag

That lets a strategy buy forward, and lets the placebo move an order to a
different week without changing its size.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

import numpy as np
import pandas as pd

from ration.config import CONSUMPTION_LAG_WEEKS


@dataclass(frozen=True)
class Purchase:
    """Kilos ordered in ``week``, arriving ``lag_weeks`` later."""

    week: int
    kg: float

    def __post_init__(self) -> None:
        if self.week < 0:
            raise ValueError(f"purchase week must be >= 0, got {self.week}")
        if self.kg < 0:
            raise ValueError(f"purchase kg must be >= 0, got {self.kg}")


Plan = Sequence[Purchase]


@dataclass(frozen=True)
class WeekContext:
    """Everything a strategy may know when deciding week ``week``.

    Treat this as a closed set. Adding a field is a licence to use it, so the
    decision to add one belongs to the engine owner, not to an individual
    strategy.
    """

    week: int
    product: str
    as_of: pd.Timestamp
    history: pd.DataFrame
    forecasts: dict[str, pd.DataFrame]
    stock_kg: float
    capacity_kg: float
    shelf_life_days: int
    lag_weeks: int = CONSUMPTION_LAG_WEEKS
    weeks: tuple[date, ...] = ()

    def target_date(self, offset: int) -> date | None:
        """Week start ``offset`` weeks from the decision week, or None if out of range."""
        index = self.week + offset
        if not 0 <= index < len(self.weeks):
            return None
        return self.weeks[index]

    def forecast(self, variable: str) -> pd.DataFrame:
        """The forecast frame for ``variable``; empty if not provided."""
        return self.forecasts.get(variable, pd.DataFrame())

    def forecast_at(self, variable: str, offset: int, column: str = "p50") -> float | None:
        """A single forecast value ``offset`` weeks from now, or None."""
        target = self.target_date(offset)
        frame = self.forecast(variable)
        if target is None or frame.empty:
            return None
        match = frame.loc[frame["target_week"] == target]
        if match.empty:
            return None
        return float(match[column].iloc[0])

    def demand_forecast(self, offset: int, column: str = "p50") -> float | None:
        return self.forecast_at("demand_kg", offset, column)

    def price_forecast(self, offset: int, column: str = "p50") -> float | None:
        return self.forecast_at("purchase_price_eur", offset, column)

    def history_for(self, offset: int, variable: str = "demand_kg") -> float | None:
        """Realised ``variable`` at week ``week + offset``, when it is already known."""
        target = self.target_date(offset)
        if target is None or self.history.empty:
            return None
        match = self.history.loc[self.history["week_start"] == target]
        if match.empty:
            return None
        return float(match[variable].iloc[0])


class Strategy(Protocol):
    """Implement this, and the harness can backtest your purchasing logic."""

    name: str

    def decide(self, ctx: WeekContext) -> Plan:
        ...


def _coverage_demand(ctx: WeekContext, coverage_week: int) -> float:
    """Best estimate of demand for ``coverage_week``, never negative."""
    value = ctx.demand_forecast(coverage_week - ctx.week)
    if value is None or not np.isfinite(value):
        value = ctx.history_for(-1, "demand_kg") or 0.0
    return max(0.0, float(value))


@dataclass
class BuyAsNeeded:
    """Order what next week needs, at this week's price.

    The default behaviour of a shopkeeper with no forecasting habit: buy for the
    week ahead, at whatever the price is today.
    """

    name: str = "buy_as_needed"

    def decide(self, ctx: WeekContext) -> Plan:
        kg = _coverage_demand(ctx, ctx.week + ctx.lag_weeks)
        return [Purchase(week=ctx.week, kg=kg)]


@dataclass
class SeasonalNaiveBuyer:
    """Order what sold in the same week last year.

    Closer than people expect for seasonal produce, and blind to price, so it
    cannot capture a promotional window.
    """

    name: str = "seasonal_naive"
    season_weeks: int = 52
    history_column: str = "demand_kg"

    def decide(self, ctx: WeekContext) -> Plan:
        kg = ctx.history_for(-self.season_weeks, self.history_column)
        if kg is None or not np.isfinite(kg):
            kg = _coverage_demand(ctx, ctx.week + ctx.lag_weeks)
        return [Purchase(week=ctx.week, kg=max(0.0, float(kg)))]


@dataclass
class AlwaysEarly:
    """Always two weeks ahead of the demand being served.

    Buys, every week, the quantity needed for the week after next. For flour it
    is nearly free; for strawberries it turns into waste.
    """

    name: str = "always_early"
    lead_weeks: int = 1

    def decide(self, ctx: WeekContext) -> Plan:
        coverage = ctx.week + ctx.lag_weeks + self.lead_weeks
        kg = _coverage_demand(ctx, coverage)
        return [Purchase(week=ctx.week, kg=kg)]


@dataclass
class PipelineStrategy:
    """The team's stub: act only on a clear forward price rise.

    Rule, intentionally simple and stated before seeing any result:

    * look at the P50 price forecast up to ``lookahead_weeks`` ahead;
    * if it rises by more than ``rise_threshold`` relative to the price now, and
      the shelf life can carry the goods that long, buy ``extra_share`` of the
      need early;
    * everything bought early is credited against the order for the week it was
      meant to cover, so total volume stays comparable to the other strategies.

    The real pipeline replaces this class by implementing the same ``decide``.
    """

    name: str = "pipeline"
    rise_threshold: float = 0.08
    lookahead_weeks: int = 4
    extra_share: float = 0.25
    min_shelf_life_days: int = 28
    _credits: dict[int, float] = field(default_factory=dict, repr=False)

    def decide(self, ctx: WeekContext) -> Plan:
        coverage = ctx.week + ctx.lag_weeks
        need = _coverage_demand(ctx, coverage)

        # Whatever was pre-bought for this coverage week is deducted here.
        credited = self._credits.pop(coverage, 0.0)
        kg = max(0.0, need - credited)

        if self._should_buy_early(ctx):
            extra = self.extra_share * need
            if extra > 0.0 and kg > 0.0:
                kg += extra
                early_coverage = coverage + self.lookahead_weeks
                self._credits[early_coverage] = (
                    self._credits.get(early_coverage, 0.0) + extra
                )

        return [Purchase(week=ctx.week, kg=kg)]

    def _should_buy_early(self, ctx: WeekContext) -> bool:
        if ctx.shelf_life_days < self.min_shelf_life_days:
            return False

        now = ctx.price_forecast(ctx.lag_weeks)
        later = ctx.price_forecast(ctx.lag_weeks + self.lookahead_weeks)
        if now is None or later is None or now <= 0.0:
            return False
        return (later / now) - 1.0 > self.rise_threshold


@dataclass
class PlaceboStrategy:
    """Pipeline's volumes on a randomly shifted calendar.

    Same kilos, same triggers, but each order lands in a week drawn uniformly
    from ``[0, max_shift]`` weeks ahead of when Pipeline would have placed it.
    It is the null hypothesis: if Pipeline cannot beat this distribution, its
    timing signal is worth nothing.

    The shift is non-negative on purpose. An order cannot be placed in the past,
    so allowing negative shifts would hand the placebo an impossible calendar
    and make the comparison unfair in the other direction.
    """

    seed: int = 0
    max_shift: int = 2
    name: str = "placebo"
    _inner: PipelineStrategy = field(default_factory=PipelineStrategy, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def decide(self, ctx: WeekContext) -> Plan:
        plan = self._inner.decide(ctx)
        shift = int(self._rng.integers(0, self.max_shift + 1))
        return [Purchase(week=purchase.week + shift, kg=purchase.kg) for purchase in plan]


def default_strategies(placebo_seed: int = 0) -> list[Strategy]:
    """The five strategies the report compares, in report order."""
    return [
        BuyAsNeeded(),
        SeasonalNaiveBuyer(),
        AlwaysEarly(),
        PipelineStrategy(),
        PlaceboStrategy(seed=placebo_seed),
    ]
