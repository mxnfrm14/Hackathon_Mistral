"""Deterministic guards on the planner's plan, applied outside the LLM.

- unanimous CALM (no brief missing) -> NO_ACTION, no recommendations
- ACT with no recommendation -> NO_ACTION; NO_ACTION keeps no recommendation
- purchase of an unknown ingredient, or of an item a brief marks BLOCKED -> removed
- staffing without a staffing brief -> removed
- purchase above the free capacity of its storage zone -> flagged for the human
- a specialist that ignored the events in the horizon -> flagged
- status is always PENDING_HUMAN
"""

from __future__ import annotations

from .schemas import SPECIALISTS, AgentBrief, BusinessPlan, Decision, EventsNote, Verdict


def apply_guards(
    plan: BusinessPlan,
    briefs: dict[str, AgentBrief],
    *,
    ingredients: dict,
    free_capacity_kg: dict[str, float],
    events_in_horizon: list[str],
    events_note: EventsNote | None,
) -> BusinessPlan:
    p = plan.model_copy(deep=True)
    notes = p.guard_notes
    missing = [a.value for a in SPECIALISTS if a.value not in briefs]
    if missing:
        notes.append(f"briefs missing (agent failed): {missing}. The human must review.")
    if events_note is None:
        notes.append("events note missing: events were not analysed before the specialists.")

    if not missing and briefs and all(b.verdict == Verdict.CALM for b in briefs.values()):
        if p.decision != Decision.NO_ACTION or p.recommendations:
            notes.append(f"unanimous CALM: {p.decision.value} forced to NO_ACTION")
        p.decision, p.recommendations = Decision.NO_ACTION, []

    blocked: dict[str, list[str]] = {}
    for name, b in briefs.items():
        for f in b.findings:
            if f.verdict == Verdict.BLOCKED:
                blocked.setdefault(f.item, []).append(name)

    kept = []
    for r in p.recommendations:
        if r.kind == "PURCHASE":
            if r.item not in ingredients:
                notes.append(f"purchase of unknown ingredient {r.item!r} removed")
                continue
            if r.item in blocked:
                notes.append(f"purchase of {r.item} removed: BLOCKED by {blocked[r.item]}")
                if r.item not in " ".join(p.watch_list):
                    p.watch_list.append(f"{r.item}: blocked by {blocked[r.item]}")
                continue
            ing = ingredients[r.item]
            free = free_capacity_kg.get(ing.storage_zone)
            kg = r.quantity * ing.kg_per_unit
            if free is not None and kg > free:
                notes.append(
                    f"{r.item}: {kg:.0f} kg exceeds the free {ing.storage_zone} capacity "
                    f"({free:.0f} kg) if delivered at once: stagger deliveries."
                )
        elif r.kind == "STAFFING" and "staffing" not in briefs:
            notes.append("staffing recommendation removed: no staffing brief")
            continue
        kept.append(r)
    p.recommendations = kept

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
        covered = {r.related_event for r in p.recommendations if r.related_event}
        text = " ".join(a.option + " " + a.reason for a in p.rejected_alternatives)
        text += " " + " ".join(p.watch_list) + " " + p.summary
        silent = [e for e in events_in_horizon if e not in covered and e not in text]
        if silent:
            notes.append(f"planner did not address events: {silent}")

    p.status = "PENDING_HUMAN"
    return p
