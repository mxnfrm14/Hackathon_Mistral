"""The harness: slices, week contexts, and the forward pass.

Three slices are defined once and never tuned:

* **train** — years 1 and 2. Nothing is measured here; it exists to give the
  baselines something to look back at.
* **validation** — the first half of year 3. This is the only slice anyone
  iterates against, and the only one ``make backtest`` touches.
* **blind** — the last six months. ``run_blind_test`` refuses to run unless
  ``BLIND=1`` is set, so nobody reads those numbers while still building.

A ``WeekContext`` is built once per (product, week) and reused by every
strategy. That is both faster and fairer: all strategies see byte-identical
inputs, so any difference in result comes from their decisions.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ration.backtest.simulate import StockSimulator, aggregate_weeks
from ration.backtest.strategies import (
    Plan,
    Purchase,
    Strategy,
    WeekContext,
    default_strategies,
)
from ration.backtest.truth import TruthStore
from ration.config import (
    CONSUMPTION_LAG_WEEKS,
    PLACEBO_DRAWS,
    SEED,
    VARIABLES,
)
from ration.forecast.base import ForecastClient
from ration.forecast.baselines import SeasonalNaiveClient
from ration.synth.generate_market import GeneratorParams

# Weeks per year, used to cut the slices. 52 keeps the arithmetic readable and
# matches the generator's monthly grid closely enough (156 weeks for 36 months).
WEEKS_PER_YEAR = 52
BLIND_ENV_VAR = "BLIND"


@dataclass(frozen=True)
class Slice:
    """A measured window, expressed in week indices ``[start, stop)``."""

    name: str
    start: int
    stop: int

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"{self.name}: start must be >= 0, got {self.start}")
        if self.stop <= self.start:
            raise ValueError(
                f"{self.name}: stop must be > start, got {self.start}..{self.stop}"
            )

    @property
    def n_weeks(self) -> int:
        return self.stop - self.start


def make_slices(n_weeks: int) -> dict[str, Slice]:
    """train / validation / blind, sized from the length of the history."""
    train_stop = 2 * WEEKS_PER_YEAR
    validation_stop = train_stop + WEEKS_PER_YEAR // 2
    if n_weeks < validation_stop + 1:
        raise ValueError(
            f"need at least {validation_stop + 1} weeks for three slices, got {n_weeks}"
        )
    return {
        "train": Slice("train", 0, min(train_stop, n_weeks)),
        "validation": Slice("validation", train_stop, min(validation_stop, n_weeks)),
        "blind": Slice("blind", validation_stop, n_weeks),
    }


def default_clients(market: pd.DataFrame) -> dict[str, ForecastClient]:
    """The forecasters the report runs with, until a real model is plugged in.

    Seasonal naive for **both** variables, on purpose. Persistence and spot both
    extend the last observation flat, so a price forecast built on them can never
    rise and the pipeline's forward-price trigger can never fire: on validation
    it fires 0 times out of 81. Seasonal naive is the only baseline here that
    carries a forward price movement, which is what the trigger needs (4 out of
    81 on validation). Using the same client for demand and price also keeps the
    comparison honest: every strategy sees the same pair of forecasts, and only
    the real models replace them.

    Needs at least ``season_weeks`` of history before the first decision.
    """
    return {
        "demand_kg": SeasonalNaiveClient(market),
        "purchase_price_eur": SeasonalNaiveClient(market),
    }


@dataclass
class StrategyReport:
    """One strategy's result on one slice, ready for tabulation."""

    strategy: str
    totals: pd.DataFrame  # one row per product plus an "all" row
    weekly: pd.DataFrame  # per product, per week
    purchases: dict[str, dict[int, float]] = field(default_factory=dict)

    def cost_series(self) -> tuple[np.ndarray, np.ndarray]:
        """Weekly cost and kilos sold, pooled over products."""
        return (
            self.weekly["cost_eur"].to_numpy(dtype=float),
            self.weekly["sold_kg"].to_numpy(dtype=float),
        )


@dataclass
class SliceReport:
    """Everything a slice produced, indexed by strategy name."""

    slice: Slice
    strategies: dict[str, StrategyReport] = field(default_factory=dict)
    baseline: str = "buy_as_needed"

    def baseline_report(self) -> StrategyReport:
        return self.strategies[self.baseline]


def _build_contexts(
    store: TruthStore,
    params: GeneratorParams,
    window: Slice,
    horizon_weeks: int,
    clients: Mapping[str, ForecastClient],
) -> dict[str, list[WeekContext]]:
    """One context list per product, for the weeks this slice decides on.

    ``clients`` maps each forecast variable to the forecaster that produces it,
    so a real model can be dropped in for demand while prices stay on a baseline.

    Decisions start ``lag`` weeks before the measured window so that week
    ``window.start`` already has stock: an order placed at ``start - lag`` lands
    exactly on ``start``.
    """
    lag = CONSUMPTION_LAG_WEEKS
    missing = [variable for variable in VARIABLES if variable not in clients]
    if missing:
        raise ValueError(f"no forecast client configured for {missing}")

    contexts: dict[str, list[WeekContext]] = {}

    for product in store.products:
        spec = params.product(product)
        weeks = store.weeks(product)
        first_decision = max(0, window.start - lag)
        contexts[product] = []

        for week in range(first_decision, min(window.stop, len(weeks))):
            as_of = pd.Timestamp(store.row_at(product, week)["issued_at"])
            store.set_cursor(as_of)

            history = store.view(as_of, product)
            forecasts = {
                variable: clients[variable].forecast(
                    product, variable, as_of, horizon_weeks
                )
                for variable in VARIABLES
            }
            contexts[product].append(
                WeekContext(
                    week=week,
                    product=product,
                    as_of=as_of,
                    history=history,
                    forecasts=forecasts,
                    stock_kg=0.0,  # filled in during the forward pass
                    capacity_kg=spec.capacity_kg,
                    shelf_life_days=spec.shelf_life_days,
                    lag_weeks=lag,
                    weeks=weeks,
                )
            )
    return contexts


def run_strategy(
    strategy: Strategy,
    store: TruthStore,
    params: GeneratorParams,
    window: Slice,
    contexts: dict[str, list[WeekContext]],
) -> StrategyReport:
    """Let ``strategy`` decide every week and settle each week as it happens.

    Decision and settlement are interleaved, not batched. A strategy that needs
    to know its current stock must see the stock its *own* earlier orders left
    behind, so the simulator has to have replayed every week before the next
    decision is taken. The contexts are precomputed, but ``stock_kg`` is filled
    in from the live simulator at the moment of the decision.
    """
    lag = CONSUMPTION_LAG_WEEKS
    weekly_frames: list[pd.DataFrame] = []
    totals_rows: list[dict[str, object]] = []
    purchases_by_product: dict[str, dict[int, float]] = {}

    for product, product_contexts in contexts.items():
        spec = params.product(product)
        series = store.realised(product)
        prices = series["price_eur"].to_numpy(dtype=float)

        sim = StockSimulator(
            product=product,
            capacity_kg=spec.capacity_kg,
            shelf_life_days=spec.shelf_life_days,
            lag_weeks=lag,
        )

        by_week = {ctx.week: ctx for ctx in product_contexts}
        purchases: dict[int, float] = {}
        cost_by_coverage_week: dict[int, float] = {}
        rows: list[dict[str, object]] = []
        window_cost = 0.0
        window_purchased = 0.0

        week_stop = min(window.stop, len(series))
        for week in range(week_stop):
            ctx = by_week.get(week)
            if ctx is not None:
                plan: Plan = strategy.decide(
                    dataclasses.replace(ctx, stock_kg=sim.current_stock())
                )
                for purchase in plan:
                    if not isinstance(purchase, Purchase):
                        raise TypeError(
                            f"{strategy.name}.decide must return Purchase objects, "
                            f"got {type(purchase).__name__}"
                        )
                    if purchase.kg <= 0.0:
                        continue
                    if purchase.week < week:
                        raise ValueError(
                            f"{strategy.name} tried to order in week {purchase.week} "
                            f"while deciding week {week}: an order cannot be placed "
                            f"in the past"
                        )
                    if purchase.week >= len(prices):
                        raise IndexError(
                            f"{strategy.name} ordered for week {purchase.week}, "
                            f"beyond the realised range 0..{len(prices) - 1}"
                        )
                    # Paid at the week the order is placed, which is what the shop
                    # actually pays. A deferred order is charged its own week's
                    # price, never the price known when the decision was taken.
                    price = float(prices[purchase.week])
                    sim.register_purchase(purchase.week, purchase.kg, price)
                    purchases[purchase.week] = (
                        purchases.get(purchase.week, 0.0) + purchase.kg
                    )
                    coverage = purchase.week + lag
                    if window.start <= coverage < window.stop:
                        window_cost += purchase.kg * price
                        window_purchased += purchase.kg
                        cost_by_coverage_week[coverage] = (
                            cost_by_coverage_week.get(coverage, 0.0)
                            + purchase.kg * price
                        )

            sim.begin_week(week)
            realised = series.iloc[week]
            outcome = sim.finish_week(
                week,
                demand_kg=float(realised["demand_kg"]),
                week_start=realised["week_start"],
                price_eur=float(realised["price_eur"]),
            )
            if week >= window.start:
                rows.append(outcome.__dict__)

        result = aggregate_weeks(
            pd.DataFrame(rows),
            product=product,
            cost_eur=window_cost,
            kg_purchased=window_purchased,
            max_stock_kg=sim.max_stock_kg,
        )
        purchases_by_product[product] = purchases

        rows_frame = result.weeks.copy()
        rows_frame["strategy"] = strategy.name
        rows_frame["product"] = product
        # Cost is attributed to the week the stock was bought *for*, so the
        # weekly series sums to the same total as the headline figure.
        rows_frame["cost_eur"] = [
            cost_by_coverage_week.get(int(week), 0.0) for week in rows_frame["week"]
        ]
        weekly_frames.append(rows_frame)

        totals_rows.append(
            {
                "strategy": strategy.name,
                "product": product,
                "cost_eur": result.cost_eur,
                "kg_sold": result.kg_sold,
                "kg_wasted": result.kg_wasted,
                "kg_stockout": result.kg_stockout,
                "kg_demand": result.kg_demand,
                "kg_rejected": result.kg_rejected,
                "max_stock_kg": result.max_stock_kg,
                "cost_per_kg_eur": result.cost_per_kg_eur,
                "fill_rate": result.fill_rate,
                "waste_rate": result.waste_rate,
            }
        )

    weekly = pd.concat(weekly_frames, ignore_index=True)
    totals = pd.DataFrame(totals_rows)

    pooled = {
        "strategy": strategy.name,
        "product": "all",
        "cost_eur": float(totals["cost_eur"].sum()),
        "kg_sold": float(totals["kg_sold"].sum()),
        "kg_wasted": float(totals["kg_wasted"].sum()),
        "kg_stockout": float(totals["kg_stockout"].sum()),
        "kg_demand": float(totals["kg_demand"].sum()),
        "kg_rejected": float(totals["kg_rejected"].sum()),
        "max_stock_kg": float(totals["max_stock_kg"].max()),
    }
    pooled["cost_per_kg_eur"] = (
        pooled["cost_eur"] / pooled["kg_sold"] if pooled["kg_sold"] > 0 else float("inf")
    )
    pooled["fill_rate"] = (
        pooled["kg_sold"] / pooled["kg_demand"] if pooled["kg_demand"] > 0 else 1.0
    )
    pooled["waste_rate"] = (
        pooled["kg_wasted"] / (pooled["kg_sold"] + pooled["kg_wasted"])
        if (pooled["kg_sold"] + pooled["kg_wasted"]) > 0
        else 0.0
    )
    totals = pd.concat([totals, pd.DataFrame([pooled])], ignore_index=True)

    return StrategyReport(
        strategy=strategy.name,
        totals=totals,
        weekly=weekly,
        purchases=purchases_by_product,
    )


def run_slice(
    store: TruthStore,
    params: GeneratorParams,
    window: Slice,
    strategies: Sequence[Strategy] | None = None,
    clients: Mapping[str, ForecastClient] | None = None,
    horizon_weeks: int = 8,
) -> SliceReport:
    """Build the contexts once, then run every strategy over them."""
    if clients is None:
        clients = default_clients(store.market)
    strategies = list(strategies or default_strategies())

    contexts = _build_contexts(store, params, window, horizon_weeks, clients)
    report = SliceReport(slice=window)
    for strategy in strategies:
        # A fresh store cursor per strategy keeps the served-watermark metric
        # meaningful: it accumulates across the whole run, on purpose.
        report.strategies[strategy.name] = run_strategy(
            strategy, store, params, window, contexts
        )
    return report


def placebo_distribution(
    store: TruthStore,
    params: GeneratorParams,
    window: Slice,
    clients: Mapping[str, ForecastClient],
    draws: int = PLACEBO_DRAWS,
    horizon_weeks: int = 8,
    base_seed: int = SEED,
) -> np.ndarray:
    """€/kg for ``draws`` independent placebo runs, for the p-value.

    The contexts are built once and reused: the placebo differs from the
    pipeline only in *when* it executes, never in what it knows.
    """
    from ration.backtest.strategies import PlaceboStrategy

    contexts = _build_contexts(store, params, window, horizon_weeks, clients)
    result = np.empty(draws, dtype=float)
    for draw in range(draws):
        strategy = PlaceboStrategy(seed=base_seed + draw)
        report = run_strategy(strategy, store, params, window, contexts)
        result[draw] = report.totals.loc[
            report.totals["product"] == "all", "cost_per_kg_eur"
        ].iloc[0]
    return result


def run_validation(
    market: pd.DataFrame,
    params: GeneratorParams | None = None,
    clients: Mapping[str, ForecastClient] | None = None,
    horizon_weeks: int = 8,
) -> SliceReport:
    """The only slice ``make backtest`` reports on."""
    params = params or GeneratorParams()
    store = TruthStore(market)
    slices = make_slices(min(store.n_weeks(p) for p in store.products))
    return run_slice(
        store,
        params,
        slices["validation"],
        clients=clients,
        horizon_weeks=horizon_weeks,
    )


def run_blind_test(
    market: pd.DataFrame,
    params: GeneratorParams | None = None,
    clients: Mapping[str, ForecastClient] | None = None,
    horizon_weeks: int = 8,
) -> SliceReport:
    """The last six months. Refuses to run without ``BLIND=1``.

    The guard is the whole point: while developing, you are not allowed to look.
    Set the variable once, read the numbers once, and report them as they came
    out.
    """
    if os.environ.get(BLIND_ENV_VAR) != "1":
        raise PermissionError(
            "run_blind_test() is sealed. Re-run with BLIND=1 in the environment, "
            "and only after the validation numbers are frozen."
        )

    params = params or GeneratorParams()
    store = TruthStore(market)
    slices = make_slices(min(store.n_weeks(p) for p in store.products))
    return run_slice(
        store,
        params,
        slices["blind"],
        clients=clients,
        horizon_weeks=horizon_weeks,
    )
