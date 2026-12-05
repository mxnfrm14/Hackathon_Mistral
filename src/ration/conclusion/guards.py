"""Round 2, not wired. Deterministic guards applied to the planner's conclusion, outside the LLM.

These are the decision-level rules of spec 7.1/7.2. The full validator suite of spec 8
(shelf_life_gate, storage_cap, size_cap, price_sanity, numeric_grounding...) is a
separate step (TODO(validators))."""

from __future__ import annotations

from ..agents.schemas import (
    AUDITORS,
    AgentBrief,
    ChallengeReport,
    Conclusion,
    Decision,
    Verdict,
)


def apply_guards(
    conclusion: Conclusion, briefs: dict[str, AgentBrief], challenge: ChallengeReport | None = None
) -> Conclusion:
    c = conclusion.model_copy(deep=True)
    missing = [a.value for a in AUDITORS if a.value not in briefs]
    verdicts = [b.verdict for b in briefs.values()]

    if not missing and verdicts and all(v == Verdict.CALM for v in verdicts):
        if c.decision != Decision.NO_ACTION or c.orders:
            c.guard_notes.append(f"unanimous CALM: {c.decision.value} forced to NO_ACTION")
        c.decision, c.orders = Decision.NO_ACTION, []

    blocked = [a for a, b in briefs.items() if b.verdict == Verdict.BLOCKED]
    if c.decision == Decision.BUY_NOW and (blocked or missing):
        why = f"blocked by {blocked}" if blocked else f"missing briefs {missing}"
        c.guard_notes.append(f"BUY_NOW not allowed ({why}): changed to ESCALATE")
        c.decision, c.orders = Decision.ESCALATE, []

    wrong = [o.product for o in c.orders if o.product != c.product]
    if wrong:
        c.guard_notes.append(f"orders for other products removed: {wrong}")
        c.orders = [o for o in c.orders if o.product == c.product]

    if missing:
        c.guard_notes.append(f"briefs missing (agent failed): {missing}")
    if challenge and challenge.stance == "OBJECT":
        high = [o.claim for o in challenge.objections if o.severity == "HIGH"]
        c.guard_notes.append(f"contrarian objects (HIGH): {high}. The human must read it.")
    c.status = "PENDING_HUMAN"
    return c
