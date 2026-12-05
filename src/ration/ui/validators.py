"""Client-side validators, recomputed live while the merchant moves the sliders.

Same rules as spec §8. Each returns ``ValidatorResult(name, passed, detail)``. The
backend validator suite does not exist yet (``TODO(validators)`` in
``agents/src/ration/conclusion/guards.py``); until it does, this module is the
reference. Pure functions, no Streamlit import, so they are unit tested.

Stock model: purchases of week ``w`` arrive on day ``7*w`` and expire on day
``7*w + shelf_life_days``. Demand is the P50 demand forecast, spread evenly over
the seven days of the week and served first-expiring-first-out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .contract import DemoRun, ProductParams

# A batch may lose a few hundred grams to rounding before we call it waste.
WASTE_TOLERANCE_KG = 0.5
# The anticipated part of a week's purchase may cover at most this share of the
# next week's P90 need (spec §8 size_cap: "≤ 50 % du besoin P90").
SIZE_CAP_SHARE = 0.5
PRICE_LOW_FACTOR = 0.5
PRICE_HIGH_FACTOR = 2.0


@dataclass(frozen=True)
class ValidatorResult:
    name: str
    passed: bool
    detail: str
    weeks: tuple[int, ...] = ()


@dataclass
class StockProjection:
    peak_kg: list[float] = field(default_factory=list)  # right after the week's delivery
    end_kg: list[float] = field(default_factory=list)  # end of the week
    waste_kg: list[float] = field(default_factory=list)  # plan kg expiring in that week
    unmet_kg: list[float] = field(default_factory=list)  # demand not served
    expired_batches: list[tuple[int, float]] = field(default_factory=list)  # (bought week, kg)


def project_stock(
    params: ProductParams, plan_kg: dict[int, float], demand_kg: list[float]
) -> StockProjection:
    """Daily first-expiring-first-out simulation over ``len(demand_kg)`` weeks."""
    weeks = len(demand_kg)
    # batch = [kg left, expiry day, bought week]; week -1 is the opening stock
    batches: list[list[float]] = []
    if params.initial_stock_kg > 0:
        batches.append([params.initial_stock_kg, params.initial_stock_days_left, -1])
    proj = StockProjection(
        peak_kg=[0.0] * weeks, end_kg=[0.0] * weeks, waste_kg=[0.0] * weeks, unmet_kg=[0.0] * weeks
    )
    for day in range(7 * weeks):
        week = day // 7
        for b in [b for b in batches if b[1] <= day]:
            if b[0] > WASTE_TOLERANCE_KG and b[2] >= 0:
                proj.waste_kg[week] += b[0]
                proj.expired_batches.append((int(b[2]), round(b[0], 1)))
            batches.remove(b)
        if day % 7 == 0:
            kg = float(plan_kg.get(week, 0.0))
            if kg > 0:
                batches.append([kg, day + params.shelf_life_days, week])
            proj.peak_kg[week] = sum(b[0] for b in batches)
        need = demand_kg[week] / 7
        for b in sorted(batches, key=lambda b: b[1]):
            take = min(b[0], need)
            b[0] -= take
            need -= take
            if need <= 1e-9:
                break
        proj.unmet_kg[week] += max(0.0, need)
        batches = [b for b in batches if b[0] > 1e-9]
        if day % 7 == 6:
            proj.end_kg[week] = sum(b[0] for b in batches)
    for name in ("peak_kg", "end_kg", "waste_kg", "unmet_kg"):
        setattr(proj, name, [round(v, 1) for v in getattr(proj, name)])
    return proj


@dataclass
class PlanCheck:
    results: list[ValidatorResult]
    projection: StockProjection
    total_kg: float
    total_cost_eur: float

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)


def _fmt_weeks(weeks: list[int]) -> str:
    return ", ".join(f"W{w}" for w in weeks)


def check_plan(run: DemoRun, plan_kg: dict[int, float]) -> PlanCheck:
    """Run the four client-side validators on ``plan_kg`` (week -> kg)."""
    params = run.product_params
    demand = run.forecast("demand_kg")
    price = run.forecast("purchase_price_eur")
    recommended = {wp.week: wp for wp in run.plan()}
    horizon = max([len(demand)] + [w + 1 for w in plan_kg])
    p50_demand = [demand[w].p50 if w < len(demand) else 0.0 for w in range(horizon)]
    p90_demand = [demand[w].p90 if w < len(demand) else 0.0 for w in range(horizon)]

    def unit_price(w: int) -> float | None:
        wp = recommended.get(w)
        if wp and wp.expected_price_eur is not None:
            return wp.expected_price_eur
        return price[w].p50 if w < len(price) else None

    total_kg = round(sum(plan_kg.values()), 1)
    total_cost = round(sum(kg * (unit_price(w) or 0.0) for w, kg in plan_kg.items()), 2)

    if params is None:
        missing = ValidatorResult(
            "product_params", False, "Product parameters missing: cannot validate."
        )
        return PlanCheck([missing], StockProjection(), total_kg, total_cost)

    proj = project_stock(params, plan_kg, p50_demand)
    results: list[ValidatorResult] = []

    expired = sorted({w for w, _ in proj.expired_batches})
    lost = round(sum(kg for _, kg in proj.expired_batches), 1)
    results.append(
        ValidatorResult(
            "shelf_life_gate",
            not expired,
            f"Shelf life {params.shelf_life_days} d: {lost:g} kg bought in "
            f"{_fmt_weeks(expired)} would expire before being sold."
            if expired
            else f"Everything sells before expiry ({params.shelf_life_days} d).",
            tuple(expired),
        )
    )

    over = [w for w, kg in enumerate(proj.peak_kg) if kg > params.capacity_kg + 1e-6]
    peak = max(proj.peak_kg, default=0.0)
    results.append(
        ValidatorResult(
            "storage_cap",
            not over,
            f"Projected stock {peak:g} kg in {_fmt_weeks(over)}: above capacity "
            f"({params.capacity_kg:g} kg)."
            if over
            else f"Projected stock peaks at {peak:g} kg for {params.capacity_kg:g} kg capacity.",
            tuple(over),
        )
    )

    too_big = []
    for w, kg in plan_kg.items():
        nxt = p90_demand[w + 1] if w + 1 < horizon else p90_demand[w]
        if kg > p90_demand[w] + SIZE_CAP_SHARE * nxt + 1e-6:
            too_big.append(w)
    over_budget = params.budget_cap_eur is not None and total_cost > params.budget_cap_eur
    if too_big:
        detail = (
            f"Quantity in {_fmt_weeks(sorted(too_big))} above the P90 need + 50% of next "
            "week's P90 need."
        )
    elif over_budget:
        detail = f"Total cost €{total_cost:,.0f} above the €{params.budget_cap_eur:,.0f} cap."
    else:
        detail = "Quantities within the cap (P90 need + 50% of next week)."
    results.append(
        ValidatorResult("size_cap", not too_big and not over_budget, detail, tuple(sorted(too_big)))
    )

    insane = []
    for w, kg in plan_kg.items():
        up = unit_price(w)
        if kg <= 0 or up is None or w >= len(price):
            continue
        if not (PRICE_LOW_FACTOR * price[w].p10 <= up <= PRICE_HIGH_FACTOR * price[w].p90):
            insane.append(w)
    results.append(
        ValidatorResult(
            "price_sanity",
            not insane,
            f"Plan price outside [0.5 × P10, 2 × P90] in {_fmt_weeks(sorted(insane))}."
            if insane
            else "Plan prices consistent with the forecast.",
            tuple(sorted(insane)),
        )
    )
    return PlanCheck(results, proj, total_kg, total_cost)
