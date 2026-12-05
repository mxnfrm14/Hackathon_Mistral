"""Display contract: what the dashboard reads from a round written by the backend.

The dashboard renders a ``RoundRun`` and nothing else. A ``RoundRun`` is the JSON that
``ration.agents.round2`` writes to ``data/runs/<run_id>.json``
(``RoundResult.to_dict()``), read as is: field names are the pipeline's own
(``ration/agents/round2/schemas.py``). Unknown fields are ignored so the pipeline can grow
without breaking the screen.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["ACT", "WATCH", "BLOCKED", "CALM"]
Decision = Literal["ACT", "NO_ACTION"]
# "bake_hours" only exists in rounds run on round 1's stored forecasts.
SeriesKind = Literal["sales", "usage", "price", "bake_hours"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class KeyNumber(_Model):
    label: str
    value: float | str
    unit: str = ""
    source: str = ""


# -- events agent ---------------------------------------------------------------------------
class EventOutlook(_Model):
    event: str
    start: str
    end: str
    weeks_until_start: int = 0
    affected_items: list[str] = Field(default_factory=list)
    measured_effect: list[KeyNumber] = Field(default_factory=list)
    forecast_captures_it: str = "UNKNOWN"
    expected_effect: str = ""


class EventsNote(_Model):
    events: list[EventOutlook] = Field(default_factory=list)
    summary: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


# -- specialists ----------------------------------------------------------------------------
class MetricChoice(_Model):
    metric: str
    item: str | None = None
    why: str = ""
    value: float | None = None
    unit: str = ""


class Finding(_Model):
    item: str
    verdict: Verdict
    key_numbers: list[KeyNumber] = Field(default_factory=list)
    note: str = ""


class EventImpact(_Model):
    event: str
    impact: str = ""


class Brief(_Model):
    agent: str
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    metrics_chosen: list[MetricChoice] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    events_considered: list[EventImpact] = Field(default_factory=list)
    alert: str | None = None
    rationale: str = ""


# -- planner --------------------------------------------------------------------------------
class Recommendation(_Model):
    kind: Literal["PURCHASE", "STAFFING"]
    item: str
    action: str
    quantity: float = Field(ge=0.0)
    unit: str = ""
    week: int = Field(ge=1)
    estimated_cost_eur: float | None = None
    priority: Literal["HIGH", "MEDIUM", "LOW"] = "MEDIUM"
    related_event: str | None = None
    supporting_agents: list[str] = Field(default_factory=list)
    rationale: str = ""


class RejectedAlternative(_Model):
    option: str
    reason: str


class Plan(_Model):
    decision: Decision
    summary: str = ""
    recommendations: list[Recommendation] = Field(default_factory=list)
    rejected_alternatives: list[RejectedAlternative] = Field(default_factory=list)
    watch_list: list[str] = Field(default_factory=list)
    status: str = "PENDING_HUMAN"
    guard_notes: list[str] = Field(default_factory=list)


# -- forecasts ------------------------------------------------------------------------------
class Actual(_Model):
    week_start: str
    value: float


class ForecastPoint(_Model):
    week: int
    target_week: str = Field(description="ISO date of the Monday of the target week")
    p10: float
    p50: float
    p90: float


class Series(_Model):
    kind: SeriesKind
    item: str
    issued_at: str
    model: str = ""
    model_size: str = ""
    last_actual_week: str = ""
    actuals: list[Actual] = Field(default_factory=list)  # measured
    forecast: list[ForecastPoint] = Field(default_factory=list)  # Timestral


class Forecasts(_Model):
    horizon_weeks: int = 8
    series: list[Series] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)


# -- run ------------------------------------------------------------------------------------
class CatalogItem(_Model):
    name: str
    label: str = ""
    unit: str = ""
    shelf_life_days: int | None = None
    storage_zone: str | None = None


class StockRow(_Model):
    ingredient: str
    quantity: float
    issued_at: str = ""
    is_fictional: bool = True


class CalendarEvent(_Model):
    event: str
    start: str
    end: str
    weeks_until_start: int = 0


class Catalog(_Model):
    products: list[CatalogItem] = Field(default_factory=list)
    ingredients: list[CatalogItem] = Field(default_factory=list)
    stock: list[StockRow] = Field(default_factory=list)
    events_in_horizon: list[CalendarEvent] = Field(default_factory=list)


class AgentMeta(_Model):
    iterations: int = 0
    tools_called: list[str] = Field(default_factory=list)
    cost_usd: float | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    ungrounded_numbers: list[float] = Field(default_factory=list)


class RoundRun(_Model):
    run_id: str
    as_of: str = Field(description="Decision instant, ISO, UTC")
    status: str = "PENDING_HUMAN"
    provenance: dict[str, str] = Field(default_factory=dict)
    catalog: Catalog = Field(default_factory=Catalog)
    plan: Plan
    events_note: EventsNote | None = None
    briefs: dict[str, Brief] = Field(default_factory=dict)
    facts: dict = Field(default_factory=dict)
    forecasts: Forecasts
    errors: dict[str, str] = Field(default_factory=dict)
    agents: dict[str, AgentMeta] = Field(default_factory=dict)
    cost_usd: float | None = None

    @property
    def run_date(self) -> str:
        return self.as_of[:10]

    def not_real(self) -> list[str]:
        """Datasets that are simulated, assumed or fictional (same rule as the backend)."""
        return [k for k, v in self.provenance.items() if not v.lower().startswith("real")]

    def _item(self, name: str) -> CatalogItem | None:
        for item in (*self.catalog.ingredients, *self.catalog.products):
            if item.name == name:
                return item
        return None

    def label(self, name: str) -> str:
        item = self._item(name)
        if item and item.label:
            return item.label
        return name.replace("_", " ").capitalize()

    def ingredient(self, name: str) -> CatalogItem | None:
        return next((i for i in self.catalog.ingredients if i.name == name), None)

    def series(self, kind: str, item: str) -> Series | None:
        return next((s for s in self.forecasts.series if s.kind == kind and s.item == item), None)

    def items(self, kind: str) -> list[str]:
        return [s.item for s in self.forecasts.series if s.kind == kind]

    def unit(self, kind: str, item: str) -> str:
        if kind == "sales":
            return "units/week"
        if kind == "bake_hours":
            return "hours/week"
        unit = (self.ingredient(item) or CatalogItem(name=item)).unit or "kg"
        return f"€/{unit}" if kind == "price" else f"{unit}/week"
