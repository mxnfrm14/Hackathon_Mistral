"""Week-by-week stock simulation with FIFO consumption and expiry.

The order of operations inside one week matters, so it is fixed here and
nowhere else:

1. **receive** — every purchase decided ``lag`` weeks ago lands in stock, up to
   the shelf capacity. Anything over capacity is rejected and still paid for.
2. **expire** — lots older than the shelf life are thrown away and counted as
   waste. A lot that arrived in week ``e`` can be sold in weeks ``e`` to
   ``e + shelf_weeks``, where ``shelf_weeks = shelf_life_days // 7``.
3. **consume** — demand is served from the oldest usable lot first (FIFO).
   Whatever cannot be served is a stockout.

Expiring before consuming is deliberate: stock that is out of date cannot serve
this week's customers, so it must become waste rather than mask a stockout.

Cost is charged at the **purchase** week, not the arrival week: ``kg * price`` of
the week the order was placed. That is what the shop actually pays.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from ration.config import CONSUMPTION_LAG_WEEKS


@dataclass
class Lot:
    """Stock that entered the shelf in one week."""

    entry_week: int
    kg: float


@dataclass
class WeekOutcome:
    """What happened in one simulated week for one product."""

    week: int
    week_start: object
    purchased_kg: float
    cost_eur: float
    received_kg: float
    rejected_kg: float
    demand_kg: float
    sold_kg: float
    wasted_kg: float
    stockout_kg: float
    closing_stock_kg: float


@dataclass
class SimulationResult:
    """Per-product totals, plus the weekly detail behind them."""

    product: str
    cost_eur: float = 0.0
    kg_purchased: float = 0.0
    kg_received: float = 0.0
    kg_rejected: float = 0.0
    kg_demand: float = 0.0
    kg_sold: float = 0.0
    kg_wasted: float = 0.0
    kg_stockout: float = 0.0
    max_stock_kg: float = 0.0
    weeks: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def cost_per_kg_eur(self) -> float:
        """Euros spent per kilo actually sold. ``inf`` if nothing was sold."""
        if self.kg_sold <= 0.0:
            return float("inf")
        return self.cost_eur / self.kg_sold

    @property
    def fill_rate(self) -> float:
        """Share of demand served. ``1.0`` when there was no demand at all."""
        if self.kg_demand <= 0.0:
            return 1.0
        return self.kg_sold / self.kg_demand

    @property
    def waste_rate(self) -> float:
        """Share of received stock thrown away."""
        if self.kg_received <= 0.0:
            return 0.0
        return self.kg_wasted / self.kg_received


class StockSimulator:
    """One product's shelf, advanced one week at a time."""

    def __init__(
        self,
        product: str,
        capacity_kg: float,
        shelf_life_days: int,
        lag_weeks: int = CONSUMPTION_LAG_WEEKS,
    ) -> None:
        if capacity_kg <= 0:
            raise ValueError(f"capacity_kg must be positive, got {capacity_kg}")
        if shelf_life_days < 0:
            raise ValueError(f"shelf_life_days must be >= 0, got {shelf_life_days}")
        if lag_weeks < 0:
            raise ValueError(f"lag_weeks must be >= 0, got {lag_weeks}")

        self.product = product
        self.capacity_kg = float(capacity_kg)
        self.shelf_life_days = int(shelf_life_days)
        self.lag_weeks = int(lag_weeks)
        # Whole weeks a lot survives on the shelf.
        self.shelf_weeks = self.shelf_life_days // 7

        self._lots: list[Lot] = []
        self._arrivals: dict[int, float] = {}
        self._result = SimulationResult(product=product)
        self._rows: list[WeekOutcome] = []
        self._last_week: int | None = None
        self._begin_received = 0.0
        self._begin_rejected = 0.0

    # ------------------------------------------------------------- inventory

    def current_stock(self) -> float:
        return float(sum(lot.kg for lot in self._lots))

    @property
    def max_stock_kg(self) -> float:
        return self._result.max_stock_kg

    # -------------------------------------------------------------- ordering

    def register_purchase(self, week: int, kg: float, price_eur: float) -> None:
        """Record an order placed in ``week``. It arrives ``lag`` weeks later."""
        if kg < 0:
            raise ValueError(f"cannot purchase negative kg ({kg})")
        if kg == 0:
            return
        self._result.cost_eur += kg * price_eur
        self._result.kg_purchased += kg
        arrival = week + self.lag_weeks
        self._arrivals[arrival] = self._arrivals.get(arrival, 0.0) + kg

    # ----------------------------------------------------------------- weeks

    def begin_week(self, week: int) -> float:
        """Receive this week's arrivals. Returns the kilos added."""
        if self._last_week is not None and week <= self._last_week:
            raise ValueError(
                f"weeks must increase: got {week} after {self._last_week}"
            )
        self._last_week = week

        incoming = self._arrivals.pop(week, 0.0)
        if incoming <= 0.0:
            self._begin_received = 0.0
            self._begin_rejected = 0.0
            return 0.0

        room = max(0.0, self.capacity_kg - self.current_stock())
        accepted = min(incoming, room)
        rejected = incoming - accepted
        if accepted > 0.0:
            self._lots.append(Lot(entry_week=week, kg=accepted))

        self._result.kg_received += accepted
        self._result.kg_rejected += rejected
        self._begin_received = accepted
        self._begin_rejected = rejected

        stock = self.current_stock()
        if stock > self._result.max_stock_kg:
            self._result.max_stock_kg = stock
        return accepted

    def finish_week(
        self, week: int, demand_kg: float, week_start: object = None, price_eur: float = 0.0
    ) -> WeekOutcome:
        """Expire what is too old, serve demand FIFO, and record the week."""
        if demand_kg < 0:
            raise ValueError(f"demand_kg must be >= 0, got {demand_kg}")

        wasted = self._expire(week)

        remaining = float(demand_kg)
        sold = 0.0
        while remaining > 0.0 and self._lots:
            lot = self._lots[0]
            take = min(lot.kg, remaining)
            lot.kg -= take
            remaining -= take
            sold += take
            if lot.kg <= 1e-12:
                self._lots.pop(0)

        stockout = remaining
        closing = self.current_stock()

        self._result.kg_demand += demand_kg
        self._result.kg_sold += sold
        self._result.kg_wasted += wasted
        self._result.kg_stockout += stockout

        outcome = WeekOutcome(
            week=week,
            week_start=week_start,
            purchased_kg=getattr(self, "_begin_received", 0.0)
            + getattr(self, "_begin_rejected", 0.0),
            cost_eur=0.0,
            received_kg=getattr(self, "_begin_received", 0.0),
            rejected_kg=getattr(self, "_begin_rejected", 0.0),
            demand_kg=float(demand_kg),
            sold_kg=sold,
            wasted_kg=wasted,
            stockout_kg=stockout,
            closing_stock_kg=closing,
        )
        self._rows.append(outcome)
        return outcome

    def _expire(self, week: int) -> float:
        """Drop lots past their shelf life, returning the kilos lost."""
        if not self._lots:
            return 0.0

        kept: list[Lot] = []
        wasted = 0.0
        for lot in self._lots:
            if week - lot.entry_week > self.shelf_weeks:
                wasted += lot.kg
            else:
                kept.append(lot)
        self._lots = kept
        return wasted

    # ---------------------------------------------------------------- output

    def result(self) -> SimulationResult:
        """Totals and the weekly detail table."""
        frame = pd.DataFrame([row.__dict__ for row in self._rows])
        self._result.weeks = frame
        return self._result


def aggregate_weeks(
    rows: pd.DataFrame,
    product: str,
    cost_eur: float,
    kg_purchased: float,
    max_stock_kg: float,
) -> SimulationResult:
    """Turn weekly outcome rows into a ``SimulationResult``.

    Shared by ``simulate_plan`` and the harness so both report a window the same
    way: whatever weeks the caller passed in are the weeks that count.
    """
    result = SimulationResult(product=product)
    result.cost_eur = float(cost_eur)
    result.kg_purchased = float(kg_purchased)
    result.max_stock_kg = float(max_stock_kg)
    result.weeks = rows.reset_index(drop=True)

    if not rows.empty:
        result.kg_demand = float(rows["demand_kg"].sum())
        result.kg_sold = float(rows["sold_kg"].sum())
        result.kg_wasted = float(rows["wasted_kg"].sum())
        result.kg_stockout = float(rows["stockout_kg"].sum())
        result.kg_received = float(rows["received_kg"].sum())
        result.kg_rejected = float(rows["rejected_kg"].sum())
    return result


def simulate_plan(
    purchases: Mapping[int, float],
    truth: pd.DataFrame,
    product: str,
    capacity_kg: float,
    shelf_life_days: int,
    lag_weeks: int = CONSUMPTION_LAG_WEEKS,
    week_start: int = 0,
    week_stop: int | None = None,
) -> SimulationResult:
    """Run one purchase plan against the realised path.

    ``purchases`` maps a purchase **week index** to kilos. The realised frame is
    the product's own series, ordered by week, and supplies the price paid and
    the demand served.

    ``week_start`` and ``week_stop`` bound the measured window. They describe the
    *demand* being served, not the purchase weeks: an order is charged to the
    window when the week it covers falls inside it. Early orders that stock the
    shelf before the window (so week ``week_start`` is not empty) are simulated
    but left out of the totals.
    """
    frame = truth.sort_values("week_start", ignore_index=True)
    if frame.empty:
        raise ValueError(f"no realised rows for product {product!r}")
    if week_stop is None:
        week_stop = len(frame)

    sim = StockSimulator(
        product=product,
        capacity_kg=capacity_kg,
        shelf_life_days=shelf_life_days,
        lag_weeks=lag_weeks,
    )

    counted_cost = 0.0
    counted_purchased = 0.0
    for week, kg in sorted(purchases.items()):
        if kg <= 0:
            continue
        if not 0 <= week < len(frame):
            raise IndexError(
                f"purchase week {week} outside the realised range 0..{len(frame) - 1}"
            )
        price = float(frame.iloc[week]["price_eur"])
        sim.register_purchase(week, kg, price)
        if week_start <= week + lag_weeks < week_stop:
            counted_cost += kg * price
            counted_purchased += kg

    rows = []
    for week in range(week_stop):
        row = frame.iloc[week]
        sim.begin_week(week)
        outcome = sim.finish_week(
            week,
            demand_kg=float(row["demand_kg"]),
            week_start=row["week_start"],
            price_eur=float(row["price_eur"]),
        )
        if week >= week_start:
            rows.append(outcome.__dict__)

    full = sim.result()
    measured = aggregate_weeks(
        pd.DataFrame(rows),
        product=product,
        cost_eur=counted_cost,
        kg_purchased=counted_purchased,
        max_stock_kg=full.max_stock_kg,
    )
    return measured
