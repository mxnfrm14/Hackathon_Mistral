"""The agent round that evaluates the Timestral forecasts.

    forecasts (Timestral, once per series, issued_at <= as_of)
        -> events agent (runs first, writes the events note)
        -> 5 specialists in parallel, each reading the events note
           (yield_finance, quality, market, storage, staffing)
        -> planner (business plan: purchases + staffing)
        -> deterministic guards -> PENDING_HUMAN

One Langfuse trace per agent, grouped by session_id = run_id, with cost per run.
"""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field

import pandas as pd

from ration.agents.llm_client import describe_error
from ration.observability import tracing

from . import metrics
from .data import DataProvider, LeakageError, VisibleData
from .forecasts import HORIZON_WEEKS, ForecastSet, SeriesForecaster, build_forecasts
from .guards import apply_guards
from .llm_client import LLMClient
from .metrics import Context
from .roles import EVENTS, PLANNER, SPECIALIST_SPECS
from .runner import AgentError, AgentRun, run_agent
from .schemas import AgentBrief, BusinessPlan, Decision, EventsNote
from .tools import get_event_calendar

# The planner is the last and longest call. If it times out, the events note and the five
# briefs are lost with it, so it gets a second attempt before the round fails.
PLANNER_ATTEMPTS = 2


@dataclass
class RoundResult:
    run_id: str
    as_of: pd.Timestamp
    provenance: dict[str, str]
    forecasts: ForecastSet
    events_note: EventsNote | None
    briefs: dict[str, AgentBrief]
    facts: dict
    plan: BusinessPlan
    runs: dict[str, AgentRun] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    catalog: dict = field(default_factory=dict)  # labels, units, stock, calendar: for display

    @property
    def usage(self) -> dict[str, int]:
        total: dict[str, int] = {}
        for r in self.runs.values():
            for k, v in r.usage.items():
                total[k] = total.get(k, 0) + v
        return total

    @property
    def cost_usd(self) -> float | None:
        costs = [r.cost_usd for r in self.runs.values() if r.cost_usd is not None]
        return round(sum(costs), 5) if costs else None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "as_of": self.as_of.isoformat(),
            "status": self.plan.status,
            "provenance": self.provenance,
            "catalog": self.catalog,
            "plan": self.plan.model_dump(mode="json"),
            "events_note": self.events_note.model_dump(mode="json") if self.events_note else None,
            "briefs": {k: b.model_dump(mode="json") for k, b in self.briefs.items()},
            "facts": self.facts,
            "forecasts": self.forecasts.to_dict(),
            "errors": self.errors,
            "agents": {
                k: {
                    "iterations": r.iterations,
                    "tools_called": [t["tool"] for t in r.tool_log],
                    "usage": r.usage,
                    "cost_usd": r.cost_usd,
                    "trace_id": r.trace_id,
                    "trace_url": r.trace_url,
                    "ungrounded_numbers": r.ungrounded_numbers,
                }
                for k, r in self.runs.items()
            },
            "usage": self.usage,
            "cost_usd": self.cost_usd,
        }


def facts_sheet(ctx: Context) -> dict:
    """Deterministic numbers the planner may quote: needs, stock, prices, staff gap."""
    out: dict = {"ingredients": {}, "zones": {}, "staff": None}
    for name in ctx.view.ingredients:
        row: dict = {}
        for metric in ("need_vs_stock", "price_trend", "expiry_risk"):
            try:
                res = metrics.compute(ctx, metric, name)
            except ValueError as exc:
                row[metric] = {"error": str(exc)}
                continue
            res.pop("weekly", None)
            res.pop("metric", None)
            res.pop("item", None)
            row[metric] = res
        out["ingredients"][name] = row
    for zone in ctx.view.storage_capacity().values:
        out["zones"][zone] = metrics.zone_saturation(ctx, zone)
    try:
        out["staff"] = metrics.staff_hours_gap(ctx)
    except ValueError as exc:
        out["staff"] = {"error": str(exc)}
    out["finance"] = dict(ctx.view.finance().values)
    return out


def display_catalog(ctx: Context) -> dict:
    """What a screen needs to name and label the run's items. Deterministic, no LLM."""
    v = ctx.view
    return {
        "products": [{"name": p.name, "label": p.label} for p in v.products.values()],
        "ingredients": [
            {
                "name": i.name,
                "label": i.label,
                "unit": i.unit,
                "shelf_life_days": i.shelf_life_days,
                "storage_zone": i.storage_zone,
            }
            for i in v.ingredients.values()
        ],
        "stock": [
            {
                "ingredient": s.ingredient,
                "quantity": s.quantity,
                "issued_at": s.issued_at.isoformat(),
                "is_fictional": s.is_fictional,
            }
            for s in v.stock()
        ],
        "events_in_horizon": get_event_calendar(ctx)["events_in_horizon"],
    }


def _header(ctx: Context) -> str:
    v = ctx.view
    return (
        f"Decision instant: {v.as_of.isoformat()}. Horizon: {ctx.forecasts.horizon_weeks} "
        f"weeks. Data provenance: {json.dumps(v.provenance, ensure_ascii=False)}.\n"
        f"Forecast source: {ctx.forecasts.source}. Forecast series available "
        f"({len(ctx.forecasts.series)}): {[f'{k}:{i}' for k, i in ctx.forecasts.series]}; "
        f"missing or failed: "
        f"{json.dumps(ctx.forecasts.errors) if ctx.forecasts.errors else 'none'}.\n"
        + (
            "These forecasts were chosen and stored by round 1: a series that is not listed "
            "was not forecast, say so and do not invent it.\n"
            if ctx.forecasts.source.startswith("round1")
            else ""
        )
    )


class NoForecastError(RuntimeError):
    """No series could be forecast, so there is nothing for the agents to evaluate.

    The message names the distinct causes once (19 series failing for the same reason is one
    cause), short enough to show on the dashboard. `errors` keeps the per-series detail.
    """

    def __init__(self, errors: dict[str, str]):
        self.errors = dict(errors)
        causes = list(dict.fromkeys(errors.values()))
        shown = "; ".join(causes[:2]) + (f"; and {len(causes) - 2} more" if causes[2:] else "")
        super().__init__(
            f"no forecast could be produced for {len(errors)} series: {shown or 'no series'}. "
            "Round 2 can still run on the forecasts round 1 already stored."
        )


def _failure(exc: Exception) -> str:
    """One line for `errors`: the agent's own message, or the exception type for API failures.
    One agent failing (bad answers, API error, timeout) is recorded, never fatal.
    A leakage error is the exception: it must stop the round."""
    if isinstance(exc, LeakageError):
        raise exc
    if isinstance(exc, AgentError):
        return str(exc)
    return describe_error(exc)


def run_round(
    provider: DataProvider,
    as_of: pd.Timestamp | object,
    llm: LLMClient,
    *,
    forecaster: SeriesForecaster | None = None,
    forecasts: ForecastSet | None = None,
    horizon_weeks: int = HORIZON_WEEKS,
    trace: bool | None = None,
    run_id: str | None = None,
) -> RoundResult:
    """`forecasts` given (round 1's stored forecasts): Timestral is not called again."""
    view = VisibleData(provider, as_of)
    run_id = run_id or f"round-{view.as_of:%Y%m%d}-{uuid.uuid4().hex[:8]}"
    if trace is None:
        trace = tracing.enabled()
    forecast_trace = (
        tracing.agent_trace(
            "ration.forecasts",
            session_id=run_id,
            input={"as_of": view.as_of.isoformat(), "horizon_weeks": horizon_weeks},
            tags=["ration", "round2"],
        )
        if trace
        else nullcontext()
    )
    if forecasts is not None:
        if forecasts.as_of != view.as_of:
            raise ValueError("the stored forecasts and the round must share the decision instant")
    else:
        with forecast_trace:  # the Timestral calls are spans: they need an active trace
            forecasts = build_forecasts(view, horizon_weeks, forecaster)
    if not forecasts.series:
        raise NoForecastError(forecasts.errors)
    ctx = Context(view, forecasts)
    header = _header(ctx)
    runs: dict[str, AgentRun] = {}
    errors: dict[str, str] = {}
    common = {"session_id": run_id, "trace": trace}

    # 1. events agent, first
    events_note: EventsNote | None = None
    try:
        runs["events"] = run_agent(
            EVENTS,
            header + "Analyse the events in the horizon and write your note.",
            llm,
            ctx,
            **common,
        )
        events_note = runs["events"].output
    except Exception as exc:  # no valid note, timeout, API error: the round goes on without it
        errors["events"] = _failure(exc)
    note_json = (
        events_note.model_dump_json(indent=1)
        if events_note
        else '{"missing": true, "fallback_calendar": ' + json.dumps(get_event_calendar(ctx)) + "}"
    )

    # 2. specialists, in parallel, all reading the events note
    task = (
        header
        + "Events note (from the events agent):\n"
        + note_json
        + ("\n\nEvaluate the forecasts for your domain, choose your metrics, emit your brief.")
    )
    with ThreadPoolExecutor(max_workers=len(SPECIALIST_SPECS)) as pool:
        futures = {
            name: pool.submit(
                run_agent, spec, task, llm, ctx, forced_fields={"agent": name}, **common
            )
            for name, spec in SPECIALIST_SPECS.items()
        }
        for name, fut in futures.items():
            try:
                runs[name] = fut.result()
            except Exception as exc:  # one specialist failing must not cost the other four
                errors[name] = _failure(exc)
    briefs: dict[str, AgentBrief] = {n: runs[n].output for n in SPECIALIST_SPECS if n in runs}

    # 3. planner
    facts = facts_sheet(ctx)
    briefs_payload = {k: b.model_dump(mode="json") for k, b in briefs.items()}
    briefs_payload.update(
        {k: {"missing": True, "error": e} for k, e in errors.items() if k in SPECIALIST_SPECS}
    )
    planner_task = (
        header
        + "Events note:\n"
        + note_json
        + "\n\nSpecialist briefs:\n"
        + json.dumps(briefs_payload, ensure_ascii=False, indent=1)
        + "\n\nFacts sheet:\n"
        + json.dumps(facts, ensure_ascii=False, default=str)
        + "\n\nProduce the business plan."
    )
    planner_sources = [
        facts,
        briefs_payload,
        events_note.model_dump(mode="json") if events_note else None,
    ]
    raw_plan = None
    for attempt in range(PLANNER_ATTEMPTS):
        try:
            runs["planner"] = run_agent(
                PLANNER, planner_task, llm, ctx, **common, extra_sources=planner_sources
            )
            raw_plan = runs["planner"].output
            break
        except LeakageError:
            raise
        except Exception as exc:  # the briefs are already paid for: never lose them
            # AgentError = the planner answered but its plan is unusable: retrying won't help.
            if isinstance(exc, AgentError) or attempt == PLANNER_ATTEMPTS - 1:
                errors["planner"] = _failure(exc)
                break
            errors["planner_retry"] = describe_error(exc)
    if raw_plan is None:  # keep the briefs: the human still gets them, with no plan
        raw_plan = BusinessPlan(
            decision=Decision.NO_ACTION,
            summary="The planner failed, so no recommendation was produced. "
            "Read the specialist briefs directly.",
        )

    # 4. guards
    horizon_events = [e["event"] for e in get_event_calendar(ctx)["events_in_horizon"]]
    plan = apply_guards(
        raw_plan,
        briefs,
        facts=facts,
        ingredients=view.ingredients,
        free_capacity_kg={z: v["free_kg"] for z, v in facts["zones"].items()},
        events_in_horizon=horizon_events,
        events_note=events_note,
    )
    if "planner" in errors:
        plan.guard_notes.append(f"planner failed: {errors['planner']}")
    elif runs["planner"].ungrounded_numbers:
        plan.guard_notes.append(
            f"planner quoted numbers not found in its inputs: {runs['planner'].ungrounded_numbers}"
        )
    if trace:
        tracing.flush()
    return RoundResult(
        run_id=run_id,
        as_of=view.as_of,
        provenance=view.provenance,
        forecasts=forecasts,
        events_note=events_note,
        briefs=briefs,
        facts=facts,
        plan=plan,
        runs=runs,
        errors=errors,
        catalog=display_catalog(ctx),
    )
