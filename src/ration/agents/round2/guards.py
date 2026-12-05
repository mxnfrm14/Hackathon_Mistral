"""Deterministic guards on the planner's plan, applied outside the LLM.

Removed or changed (the plan cannot keep them):
- every brief that answered is CALM -> NO_ACTION, no recommendations (a failed agent does not
  lift this rule)
- ACT with no recommendation -> NO_ACTION; NO_ACTION keeps no recommendation
- a recommendation with a quantity <= 0
- purchase of an unknown ingredient, of an item a brief marks BLOCKED, or of any item stored
  in a zone a brief marks BLOCKED
- purchase of an ingredient with no usage forecast (not forecast in round 1): it cannot be sized
- purchase above the P90 need of the horizon net of stock -> capped at that need
- staffing without a staffing brief; extra hours above the P90 gap -> capped at that gap

Flagged for the human (kept, with a note):
- a brief whose overall verdict is BLOCKED without naming an item
- purchases that together exceed the free capacity of a storage zone, the cash available,
  or what can be used within the ingredient's shelf life
- a specialist or a planner that ignored the events in the horizon

`guard_notes` only ever holds notes written here, and status is always PENDING_HUMAN.
"""

from __future__ import annotations

import re

from .schemas import SPECIALISTS, AgentBrief, BusinessPlan, Decision, EventsNote, Verdict


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _blocked_items(
    briefs: dict[str, AgentBrief], ingredients: dict
) -> tuple[dict[str, list[str]], list[str]]:
    """Ingredients blocked by a finding (by name, label or storage zone), and the agents whose
    overall verdict is BLOCKED without any finding that names an ingredient or a zone."""
    alias: dict[str, list[str]] = {}
    for name, ing in ingredients.items():
        alias.setdefault(_norm(name), []).append(name)
        alias.setdefault(_norm(getattr(ing, "label", name)), []).append(name)
        alias.setdefault(_norm(ing.storage_zone), []).append(name)  # a blocked zone blocks all
    blocked: dict[str, list[str]] = {}
    unresolved: list[str] = []
    for agent, b in briefs.items():
        hit = False
        for f in b.findings:
            if f.verdict != Verdict.BLOCKED:
                continue
            for ingredient in alias.get(_norm(f.item), []):
                hit = True
                if agent not in blocked.setdefault(ingredient, []):
                    blocked[ingredient].append(agent)
        if b.verdict == Verdict.BLOCKED and not hit:
            unresolved.append(agent)
    return blocked, unresolved


def _fact(facts: dict | None, *path: str) -> float | None:
    node: object = facts or {}
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return float(node) if isinstance(node, int | float) and not isinstance(node, bool) else None


def apply_guards(
    plan: BusinessPlan,
    briefs: dict[str, AgentBrief],
    *,
    ingredients: dict,
    free_capacity_kg: dict[str, float],
    events_in_horizon: list[str],
    events_note: EventsNote | None,
    facts: dict | None = None,
) -> BusinessPlan:
    """`facts` is the deterministic facts sheet (needs, prices, staff gap, finance). Without
    it the quantity, cash and shelf-life bounds cannot be checked and are skipped."""
    p = plan.model_copy(deep=True)
    notes: list[str] = []  # never trust notes the LLM wrote in this field
    p.guard_notes = notes
    missing = [a.value for a in SPECIALISTS if a.value not in briefs]
    if missing:
        notes.append(f"briefs missing (agent failed): {missing}. The human must review.")
    if events_note is None:
        notes.append("events note missing: events were not analysed before the specialists.")

    if briefs and all(b.verdict == Verdict.CALM for b in briefs.values()):
        if p.decision != Decision.NO_ACTION or p.recommendations:
            who = "unanimous CALM" if not missing else "every brief that answered is CALM"
            notes.append(f"{who}: {p.decision.value} forced to NO_ACTION")
        p.decision, p.recommendations = Decision.NO_ACTION, []
    if not briefs and (p.decision != Decision.NO_ACTION or p.recommendations):
        notes.append("no specialist brief at all: forced to NO_ACTION")
        p.decision, p.recommendations = Decision.NO_ACTION, []

    blocked, unresolved = _blocked_items(briefs, ingredients)
    for agent in unresolved:
        notes.append(
            f"{agent} is BLOCKED overall ({briefs[agent].alert or briefs[agent].rationale}): "
            "do not approve purchases before this is resolved."
        )

    staff_gap_p90 = None
    staff_weeks = (facts or {}).get("staff") or {}
    if isinstance(staff_weeks.get("weeks"), list):
        staff_gap_p90 = sum(float(w.get("gap_p90") or 0.0) for w in staff_weeks["weeks"])

    kept = []
    for r in p.recommendations:
        if r.quantity <= 0:
            notes.append(f"{r.kind} {r.item}: quantity {r.quantity:g} is not an action, removed")
            continue
        if r.kind == "PURCHASE":
            if r.item not in ingredients:
                notes.append(f"purchase of unknown ingredient {r.item!r} removed")
                continue
            if r.item in blocked:
                notes.append(f"purchase of {r.item} removed: BLOCKED by {blocked[r.item]}")
                if r.item not in " ".join(p.watch_list):
                    p.watch_list.append(f"{r.item}: blocked by {blocked[r.item]}")
                continue
            sizing = ((facts or {}).get("ingredients") or {}).get(r.item, {}).get("need_vs_stock")
            if isinstance(sizing, dict) and "error" in sizing:
                notes.append(
                    f"purchase of {r.item} removed: no usage forecast to size it "
                    f"({sizing['error']})"
                )
                continue
            cap = _fact(facts, "ingredients", r.item, "need_vs_stock", "to_buy_p90")
            if cap is not None and r.quantity > cap:
                if cap <= 0:
                    notes.append(
                        f"purchase of {r.item} removed: stock already covers the P90 need "
                        "of the horizon"
                    )
                    continue
                notes.append(
                    f"{r.item}: {r.quantity:g} {r.unit} is above the P90 need of the horizon "
                    f"net of stock, capped at {cap:g}"
                )
                if r.estimated_cost_eur is not None:
                    r.estimated_cost_eur = round(r.estimated_cost_eur * cap / r.quantity, 2)
                r.quantity = cap
        elif r.kind == "STAFFING":
            if "staffing" not in briefs:
                notes.append("staffing recommendation removed: no staffing brief")
                continue
            if staff_gap_p90 is not None and r.quantity > staff_gap_p90:
                if staff_gap_p90 <= 0:
                    notes.append(
                        "staffing recommendation removed: no hours gap in the horizon, even at P90"
                    )
                    continue
                notes.append(
                    f"staffing: {r.quantity:g} extra hours is above the P90 gap of the horizon, "
                    f"capped at {staff_gap_p90:g}"
                )
                if r.estimated_cost_eur is not None:
                    r.estimated_cost_eur = round(
                        r.estimated_cost_eur * staff_gap_p90 / r.quantity, 2
                    )
                r.quantity = round(staff_gap_p90, 1)
        kept.append(r)
    p.recommendations = kept
    purchases = [r for r in kept if r.kind == "PURCHASE"]

    # cumulative storage, per zone
    zone_kg: dict[str, float] = {}
    for r in purchases:
        ing = ingredients[r.item]
        zone_kg[ing.storage_zone] = (
            zone_kg.get(ing.storage_zone, 0.0) + r.quantity * ing.kg_per_unit
        )
    for zone, kg in zone_kg.items():
        free = free_capacity_kg.get(zone)
        if free is not None and kg > free:
            items = [r.item for r in purchases if ingredients[r.item].storage_zone == zone]
            notes.append(
                f"{items}: {kg:.0f} kg exceeds the free {zone} capacity ({free:.0f} kg) "
                "if delivered at once: stagger deliveries."
            )

    # shelf life: a purchase larger than what the P50 usage consumes before it expires
    horizon = len(staff_weeks.get("weeks") or []) or 8
    for r in purchases:
        need = _fact(facts, "ingredients", r.item, "need_vs_stock", "need_p50_horizon")
        weeks = _fact(facts, "ingredients", r.item, "expiry_risk", "max_weeks_to_buy_ahead")
        if need and weeks is not None and weeks < horizon:
            usable = need / horizon * weeks
            if r.quantity > usable:
                notes.append(
                    f"{r.item}: {r.quantity:g} {r.unit} is more than the {usable:.0f} used "
                    f"within its shelf life ({weeks:g} weeks): split into several deliveries."
                )

    # cash
    cash = _fact(facts, "finance", "cash_available_eur")
    if cash is not None and purchases:
        total, unpriced = 0.0, []
        for r in purchases:
            price = _fact(facts, "ingredients", r.item, "price_trend", "last_price_eur")
            if price is not None:
                total += r.quantity * price  # deterministic, not the LLM's estimate
            elif r.estimated_cost_eur is not None:
                total += r.estimated_cost_eur
            else:
                unpriced.append(r.item)
        if total > cash:
            notes.append(
                f"purchases cost about {total:.0f} EUR, above the cash available ({cash:.0f} EUR)."
            )
        if unpriced:
            notes.append(f"no price known for {unpriced}: cost not checked against cash.")

    if p.decision == Decision.ACT and not p.recommendations:
        notes.append("ACT with no remaining recommendation: changed to NO_ACTION")
        p.decision = Decision.NO_ACTION
    if p.decision == Decision.NO_ACTION and p.recommendations:
        notes.append("NO_ACTION cannot carry recommendations: removed")
        p.recommendations = []

    if events_in_horizon:
        for name, b in briefs.items():
            if not b.events_considered:
                notes.append(f"{name} ignored the events in the horizon: {events_in_horizon}")
        covered = {_norm(r.related_event) for r in p.recommendations if r.related_event}
        text = " ".join(a.option + " " + a.reason for a in p.rejected_alternatives)
        text = _norm(text + " " + " ".join(p.watch_list) + " " + p.summary)
        silent = [e for e in events_in_horizon if _norm(e) not in covered and _norm(e) not in text]
        if silent:
            notes.append(f"planner did not address events: {silent}")

    p.status = "PENDING_HUMAN"
    return p
