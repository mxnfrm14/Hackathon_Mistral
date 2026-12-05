"""Display contract between the RATION pipeline and the demo UI.

The UI renders a ``DemoRun`` and nothing else. Fixtures and the real backend both
produce one, so switching from fixtures to the pipeline is a data-source change,
not a display change.

Field names follow the agents' handoff schemas (``agents/src/ration/agents/shared/
schemas.py``): ``AgentBrief``, ``Conclusion``, ``Order``, ``WeekPlan`` and
``RejectedAlternative`` read the pipeline's JSON as is. The UI-only additions are
optional or documented in ``docs/UI.md``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["BUY_FAVORABLE", "BUY_RISKY", "BLOCKED", "CALM"]
Decision = Literal["BUY_NOW", "STAGGER", "ESCALATE", "NO_ACTION"]
Variable = Literal["purchase_price_eur", "demand_kg"]


class _Model(BaseModel):
    # Unknown fields from the backend are ignored so the pipeline can grow freely.
    model_config = ConfigDict(extra="ignore")


class KeyNumber(_Model):
    label: str
    value: float | str
    unit: str = ""
    source: str = ""


class AgentBrief(_Model):
    agent: str
    product: str
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    key_numbers: list[KeyNumber] = Field(default_factory=list)
    alert: str | None = None
    rationale: str = ""


class WeekPlan(_Model):
    week: int = Field(ge=0, description="Weeks from the run date, 0 = the run's week")
    kg: float = Field(ge=0.0)
    expected_price_eur: float | None = None


class Order(_Model):
    product: str
    channel: str = "metro"
    weeks_plan: list[WeekPlan] = Field(default_factory=list)


class RejectedAlternative(_Model):
    option: str
    reason: str


class Interval(_Model):
    p10: float
    p50: float
    p90: float


class Conclusion(_Model):
    decision: Decision
    rationale: str
    rejected_alternatives: list[RejectedAlternative] = Field(default_factory=list)
    orders: list[Order] = Field(default_factory=list)
    # UI additions, optional: the backend may leave them out.
    expected_gain_eur: Interval | None = None
    escalation_target: str | None = None
    guard_notes: list[str] = Field(default_factory=list)
    status: str = "PENDING_HUMAN"


class ForecastPoint(_Model):
    product: str
    variable: Variable
    target_week: str = Field(description="ISO date of the Monday of the target week")
    p10: float
    p50: float
    p90: float
    issued_at: str | None = None


class ProductParams(_Model):
    """What the client-side validators need. Mirrors ``ProductParams`` in the agents."""

    product: str
    label: str
    shelf_life_days: int = Field(gt=0)
    capacity_kg: float = Field(gt=0)
    initial_stock_kg: float = Field(default=0.0, ge=0.0)
    initial_stock_days_left: int = Field(default=0, ge=0)
    budget_cap_eur: float | None = None
    channel: str = "metro"


class CalendarEvent(_Model):
    label: str
    start: str
    end: str


class Challenge(_Model):
    """Optional summary of the contrarian agent's report."""

    stance: Literal["AGREE", "CHALLENGE", "OBJECT"]
    summary: str
    objections: list[str] = Field(default_factory=list)


class DemoRun(_Model):
    scenario: str = ""
    title: str = ""
    run_date: str
    product: str
    is_synthetic: bool = True
    product_params: ProductParams | None = None
    forecasts: list[ForecastPoint] = Field(default_factory=list)
    events: list[CalendarEvent] = Field(default_factory=list)
    briefs: list[AgentBrief] = Field(default_factory=list)
    conclusion: Conclusion
    challenge: Challenge | None = None
    run_cost_eur: float | None = None
    langfuse_trace_ids: dict[str, str] = Field(default_factory=dict)
    langfuse_trace_urls: dict[str, str] = Field(default_factory=dict)

    def forecast(self, variable: str) -> list[ForecastPoint]:
        points = [f for f in self.forecasts if f.variable == variable and f.product == self.product]
        return sorted(points, key=lambda f: f.target_week)

    def plan(self) -> list[WeekPlan]:
        """The recommended plan for this run's product, one row per week, sorted."""
        rows: dict[int, WeekPlan] = {}
        for order in self.conclusion.orders:
            if order.product != self.product:
                continue
            for wp in order.weeks_plan:
                rows[wp.week] = wp
        return [rows[w] for w in sorted(rows)]
