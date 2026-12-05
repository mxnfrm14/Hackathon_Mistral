"""Deterministic checks on the plan the merchant is about to approve.

Recomputed every time a line is dropped or a quantity changes. Same spirit as the backend
guards (``ration/agents/round2/guards.py``): they warn the human, they never decide. Pure
functions, no Streamlit import, so they are unit tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contract import Recommendation, RoundRun


@dataclass(frozen=True)
class PlanLine:
    """One recommendation as the merchant left it."""

    rec: Recommendation
    kept: bool = True
    quantity: float | None = None  # None = the recommended quantity

    @property
    def qty(self) -> float:
        return self.rec.quantity if self.quantity is None else self.quantity

    @property
    def modified(self) -> bool:
        return not self.kept or abs(self.qty - self.rec.quantity) > 1e-9

    @property
    def cost_eur(self) -> float | None:
        """Estimated cost scaled with the quantity (the planner's own unit cost)."""
        cost = self.rec.estimated_cost_eur
        if cost is None or self.rec.quantity <= 0:
            return cost
        return cost * self.qty / self.rec.quantity


@dataclass(frozen=True)
class PlanCheck:
    warnings: tuple[str, ...]
    total_cost_eur: float
    uncosted: int  # kept lines with no cost estimate
    purchases_kg_by_zone: dict[str, float]
    staff_hours: float

    @property
    def ok(self) -> bool:
        return not self.warnings


def check_plan(run: RoundRun, lines: list[PlanLine]) -> PlanCheck:
    kept = [ln for ln in lines if ln.kept and ln.qty > 0]
    warnings: list[str] = []
    by_zone: dict[str, float] = {}
    for ln in kept:
        if ln.rec.kind != "PURCHASE":
            continue
        ing = run.ingredient(ln.rec.item)
        if ing is None:
            warnings.append(f"{ln.rec.item}: not an ingredient of this bakery.")
            continue
        if ing.storage_zone:
            by_zone[ing.storage_zone] = by_zone.get(ing.storage_zone, 0.0) + ln.qty
    zones = run.facts.get("zones") or {}
    for zone, kg in by_zone.items():
        free = (zones.get(zone) or {}).get("free_kg")
        if free is not None and kg > free + 1e-6:
            warnings.append(
                f"{zone.capitalize()} storage: {kg:,.0f} kg to buy for {free:,.0f} kg free. "
                "Stagger the deliveries."
            )
    costs = [ln.cost_eur for ln in kept]
    total = sum(c for c in costs if c is not None)
    cash = (run.facts.get("finance") or {}).get("cash_available_eur")
    if cash is not None and total > cash + 1e-6:
        warnings.append(f"Estimated cost €{total:,.0f} is above the cash available (€{cash:,.0f}).")
    staff_hours = sum(ln.qty for ln in kept if ln.rec.kind == "STAFFING")
    return PlanCheck(
        warnings=tuple(warnings),
        total_cost_eur=total,
        uncosted=sum(c is None for c in costs),
        purchases_kg_by_zone=by_zone,
        staff_hours=staff_hours,
    )
