"""Run the RATION agents for one product and one decision date.

forecast -> 5 auditors in parallel (one trace each) -> planner draft -> contrarian ->
planner revision (only if challenged) -> deterministic guards -> PENDING_HUMAN.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

from ..conclusion import planner
from ..conclusion.guards import apply_guards
from ..llm import LLMClient
from ..observability import tracing
from .roles import AUDITOR_SPECS, CONTRARIAN_SPEC
from .shared.data import DataProvider, SyntheticDataProvider
from .shared.runner import AgentError, AgentRun, run_agent
from .shared.schemas import AgentBrief, ChallengeReport, Conclusion


@dataclass
class PipelineResult:
    product: str
    as_of: date
    is_synthetic: bool
    briefs: dict[str, AgentBrief]
    draft: Conclusion
    challenge: ChallengeReport
    final: Conclusion
    runs: dict[str, AgentRun] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def usage(self) -> dict[str, int]:
        total: dict[str, int] = {}
        for r in self.runs.values():
            for k, v in r.usage.items():
                total[k] = total.get(k, 0) + v
        return total

    def cost_eur(self) -> float | None:
        """Needs MISTRAL_PRICE_INPUT_EUR_PER_M and MISTRAL_PRICE_OUTPUT_EUR_PER_M."""
        pin, pout = (
            os.environ.get("MISTRAL_PRICE_INPUT_EUR_PER_M"),
            os.environ.get("MISTRAL_PRICE_OUTPUT_EUR_PER_M"),
        )
        if not (pin and pout):
            return None
        u = self.usage
        return round(
            u.get("input", 0) * float(pin) / 1e6 + u.get("output", 0) * float(pout) / 1e6, 4
        )

    def to_dict(self) -> dict:
        return {
            "product": self.product,
            "as_of": self.as_of.isoformat(),
            "is_synthetic": self.is_synthetic,
            "briefs": {k: b.model_dump(mode="json") for k, b in self.briefs.items()},
            "draft": self.draft.model_dump(mode="json"),
            "challenge": self.challenge.model_dump(mode="json"),
            "final": self.final.model_dump(mode="json"),
            "errors": self.errors,
            "ungrounded_numbers": {
                k: r.ungrounded_numbers for k, r in self.runs.items() if r.ungrounded_numbers
            },
            "trace_ids": {k: r.trace_id for k, r in self.runs.items()},
            "usage": self.usage,
            "cost_eur": self.cost_eur(),
        }


def _audit_task(product: str, dp: DataProvider) -> str:
    label = dp.product_params(product).label
    return (
        f"Decision date: Monday {dp.as_of.isoformat()} 06:00 UTC. Product: '{product}' "
        f"(label: {json.dumps(label)}). Horizon: 8 weeks. "
        f"Data is {'SYNTHETIC' if dp.is_synthetic else 'real merchant data'}. "
        "Audit your angle with your tools, then emit your brief."
    )


def run_auditors(
    product: str, llm: LLMClient, dp: DataProvider, agents: list[str] | None = None
) -> tuple[dict[str, AgentRun], dict[str, str]]:
    names = agents or list(AUDITOR_SPECS)
    task = _audit_task(product, dp)
    runs, errors = {}, {}
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        futures = {
            n: pool.submit(
                run_agent, AUDITOR_SPECS[n], task, llm, dp, {"agent": n, "product": product}
            )
            for n in names
        }
        for n, fut in futures.items():
            try:
                runs[n] = fut.result()
            except AgentError as exc:
                errors[n] = str(exc)
    return runs, errors


def _briefs_block(briefs: dict[str, AgentBrief], errors: dict[str, str]) -> str:
    payload = {k: b.model_dump(mode="json") for k, b in briefs.items()}
    payload.update({k: {"missing": True, "error": e} for k, e in errors.items()})
    return json.dumps(payload, ensure_ascii=False, indent=1)


def run_pipeline(
    product: str, as_of: date, llm: LLMClient, dp: DataProvider | None = None
) -> PipelineResult:
    dp = dp or SyntheticDataProvider(as_of)
    dp.product_params(product)  # raises on unknown product before any LLM call

    runs, errors = run_auditors(product, llm, dp)
    briefs = {n: r.output for n, r in runs.items()}
    header = f"Decision date: {dp.as_of.isoformat()}. Product: '{product}'.\n"

    draft_run = run_agent(
        planner.SPEC,
        header
        + "Auditor briefs:\n"
        + _briefs_block(briefs, errors)
        + "\n\nProduce your conclusion.",
        llm,
        dp,
        {"product": product},
    )
    runs["planner_draft"] = draft_run
    draft: Conclusion = draft_run.output

    contra_run = run_agent(
        CONTRARIAN_SPEC,
        header
        + "Auditor briefs:\n"
        + _briefs_block(briefs, errors)
        + "\n\nPlanner DRAFT conclusion:\n"
        + draft.model_dump_json(indent=1)
        + "\n\nChallenge it.",
        llm,
        dp,
        {"product": product, "challenged_decision": draft.decision.value},
    )
    runs["contrarian"] = contra_run
    challenge: ChallengeReport = contra_run.output

    final = draft
    if challenge.stance != "AGREE":
        rev = run_agent(
            planner.SPEC,
            header
            + "Auditor briefs:\n"
            + _briefs_block(briefs, errors)
            + "\n\nYour DRAFT conclusion:\n"
            + draft.model_dump_json(indent=1)
            + "\n\nContrarian report:\n"
            + challenge.model_dump_json(indent=1)
            + "\n\nRevise your conclusion (or keep it) and answer every objection "
            "in answer_to_contrarian.",
            llm,
            dp,
            {"product": product},
        )
        runs["planner_final"] = rev
        final = rev.output

    final = apply_guards(final, briefs, challenge)
    tracing.flush()
    return PipelineResult(
        product=product,
        as_of=dp.as_of,
        is_synthetic=dp.is_synthetic,
        briefs=briefs,
        draft=draft,
        challenge=challenge,
        final=final,
        runs=runs,
        errors=errors,
    )
