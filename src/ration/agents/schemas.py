"""Handoff objects of the agent round.

events agent  -> EventsNote      (read by every specialist and the planner)
specialists   -> AgentBrief      (one per domain, never a decision)
planner       -> BusinessPlan    (the only object that carries recommendations)
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentName(StrEnum):
    EVENTS = "events"
    YIELD_FINANCE = "yield_finance"
    QUALITY = "quality"
    MARKET = "market"
    STORAGE = "storage"
    STAFFING = "staffing"
    PLANNER = "planner"


SPECIALISTS: tuple[AgentName, ...] = (
    AgentName.YIELD_FINANCE,
    AgentName.QUALITY,
    AgentName.MARKET,
    AgentName.STORAGE,
    AgentName.STAFFING,
)


class Verdict(StrEnum):
    ACT = "ACT"  # this domain supports acting now (buy ahead, add staff...)
    WATCH = "WATCH"  # a real risk, quantified, but no clear move yet
    BLOCKED = "BLOCKED"  # a hard constraint of this domain forbids the obvious move
    CALM = "CALM"  # nothing unusual in the next weeks for this domain


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class KeyNumber(_Model):
    label: str
    value: float
    unit: str = ""
    source: str = Field(description="Name of the tool whose output contains this number")


# -- events agent -------------------------------------------------------------------------
class EventOutlook(_Model):
    event: str
    start: str = Field(description="ISO date of the first day of the event window")
    end: str
    weeks_until_start: int
    affected_items: list[str] = Field(default_factory=list)
    measured_effect: list[KeyNumber] = Field(
        default_factory=list, description="Uplift measured on past years, from tools"
    )
    forecast_captures_it: Literal["YES", "PARTLY", "NO", "UNKNOWN"] = Field(
        description="Does the Timestral forecast already show the event effect?"
    )
    expected_effect: str


class EventsNote(_Model):
    agent: Literal[AgentName.EVENTS] = AgentName.EVENTS
    events: list[EventOutlook] = Field(default_factory=list)
    summary: str
    confidence: float = Field(ge=0.0, le=1.0)


# -- specialists --------------------------------------------------------------------------
class MetricChoice(_Model):
    metric: str = Field(description="Metric name from the catalog")
    item: str | None = None
    why: str = Field(description="Why this metric matters for your domain right now")
    value: float | None = Field(default=None, description="Headline value from compute_metric")
    unit: str = ""


class Finding(_Model):
    item: str = Field(description="Product, ingredient, storage zone or 'staff'")
    verdict: Verdict
    key_numbers: list[KeyNumber] = Field(default_factory=list)
    note: str


class EventImpact(_Model):
    event: str
    impact: str = Field(description="What this event changes in your domain")


class AgentBrief(_Model):
    agent: AgentName
    verdict: Verdict = Field(description="Overall verdict for your domain")
    confidence: float = Field(ge=0.0, le=1.0)
    metrics_chosen: list[MetricChoice] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    events_considered: list[EventImpact] = Field(default_factory=list)
    alert: str | None = None
    rationale: str


# -- planner ------------------------------------------------------------------------------
class Decision(StrEnum):
    ACT = "ACT"
    NO_ACTION = "NO_ACTION"


class Recommendation(_Model):
    kind: Literal["PURCHASE", "STAFFING"]
    item: str = Field(description="Ingredient name for PURCHASE, 'staff' for STAFFING")
    action: str = Field(description="One sentence the merchant can act on")
    quantity: float = Field(ge=0.0, description="kg/l/units to buy, or extra hours")
    unit: str
    week: int = Field(ge=1, le=8, description="Forecast week it must be ready for (1..8)")
    estimated_cost_eur: float | None = None
    priority: Literal["HIGH", "MEDIUM", "LOW"]
    related_event: str | None = None
    supporting_agents: list[AgentName] = Field(default_factory=list)
    rationale: str


class RejectedAlternative(_Model):
    option: str
    reason: str


class BusinessPlan(_Model):
    agent: Literal[AgentName.PLANNER] = AgentName.PLANNER
    decision: Decision
    summary: str = Field(description="What the merchant should know, in 3 sentences max")
    recommendations: list[Recommendation] = Field(default_factory=list)
    rejected_alternatives: list[RejectedAlternative] = Field(default_factory=list)
    watch_list: list[str] = Field(
        default_factory=list, description="Risks to keep an eye on, no action yet"
    )
    status: Literal["PENDING_HUMAN"] = "PENDING_HUMAN"
    guard_notes: list[str] = Field(
        default_factory=list, description="Filled by deterministic guards, never by the LLM"
    )
