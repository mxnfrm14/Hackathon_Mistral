"""Handoff objects exchanged between RATION agents.

Auditor agents (yield, market, quality, storage, staffing) emit an ``AgentBrief``.
The planner emits a ``Conclusion``. The contrarian emits a ``ChallengeReport``.
No auditor can emit a recommendation: only the planner can.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ration.agents.series import KINDS, validate_request


class AgentName(StrEnum):
    YIELD = "yield"
    MARKET = "market"
    QUALITY = "quality"
    STORAGE = "storage"
    STAFFING = "staffing"
    CONTRARIAN = "contrarian"
    PLANNER = "planner"


AUDITORS: tuple[AgentName, ...] = (
    AgentName.YIELD,
    AgentName.MARKET,
    AgentName.QUALITY,
    AgentName.STORAGE,
    AgentName.STAFFING,
)


class Verdict(StrEnum):
    BUY_FAVORABLE = "BUY_FAVORABLE"  # the audited angle supports buying ahead
    BUY_RISKY = "BUY_RISKY"  # buying ahead is possible but carries a quantified risk
    BLOCKED = "BLOCKED"  # a hard constraint forbids buying ahead
    CALM = "CALM"  # nothing unusual on this angle: buy as usual


class Decision(StrEnum):
    BUY_NOW = "BUY_NOW"
    STAGGER = "STAGGER"
    ESCALATE = "ESCALATE"
    NO_ACTION = "NO_ACTION"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="ignore", use_enum_values=False)


class KeyNumber(_Strict):
    label: str
    value: float
    unit: str = ""
    source: str = Field(description="Name of the tool whose output contains this number")


class AgentBrief(_Strict):
    agent: AgentName
    product: str
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    key_numbers: list[KeyNumber] = Field(default_factory=list)
    alert: str | None = None
    notes: list[str] = Field(
        default_factory=list,
        description="Short, non-binding observations for the human (never a purchase decision)",
    )
    rationale: str


class WeekPlan(_Strict):
    week: int = Field(ge=0, le=8, description="Weeks from the decision date, 0 = this week")
    kg: float = Field(ge=0.0)
    expected_price_eur: float | None = None


class Order(_Strict):
    product: str
    channel: Literal["metro", "rungis"] = "metro"
    weeks_plan: list[WeekPlan] = Field(default_factory=list)


class RejectedAlternative(_Strict):
    option: str
    reason: str


class Conclusion(_Strict):
    agent: Literal[AgentName.PLANNER] = AgentName.PLANNER
    product: str
    decision: Decision
    rationale: str
    rejected_alternatives: list[RejectedAlternative] = Field(default_factory=list)
    orders: list[Order] = Field(default_factory=list)
    answer_to_contrarian: str | None = Field(
        default=None, description="How each contrarian objection was handled (revision round only)"
    )
    status: Literal["PENDING_HUMAN"] = "PENDING_HUMAN"
    guard_notes: list[str] = Field(
        default_factory=list, description="Filled by deterministic guards, never by the LLM"
    )


class Objection(_Strict):
    target: str = Field(description="Which agent or which part of the conclusion is challenged")
    claim: str = Field(description="The claim being challenged, quoted or paraphrased")
    counter_argument: str
    evidence: list[KeyNumber] = Field(default_factory=list)
    severity: Literal["LOW", "MEDIUM", "HIGH"]


class ChallengeReport(_Strict):
    agent: Literal[AgentName.CONTRARIAN] = AgentName.CONTRARIAN
    product: str
    challenged_decision: Decision
    stance: Literal["AGREE", "CHALLENGE", "OBJECT"]
    objections: list[Objection] = Field(default_factory=list)
    strongest_alternative: Decision | None = None
    questions_for_human: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


# --- Round 1: forecast plans -------------------------------------------------------------


class MetricChoice(_Strict):
    name: str
    why: str


class ForecastRequest(_Strict):
    kind: Literal[KINDS]  # type: ignore[valid-type]
    target: str
    reason: str = Field(description="Why Timestral must forecast this, tied to a measured number")

    @model_validator(mode="after")
    def _buildable(self) -> ForecastRequest:
        validate_request(self.kind, self.target)
        return self


class ForecastPlan(_Strict):
    agent: str
    requests: list[ForecastRequest] = Field(min_length=1, max_length=6)
    metrics_chosen: list[MetricChoice] = Field(min_length=1)
    observations: list[str] = Field(default_factory=list)
    key_numbers: list[KeyNumber] = Field(default_factory=list)
    events_considered: list[str] = Field(default_factory=list)
