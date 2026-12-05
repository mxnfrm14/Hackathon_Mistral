"""Read-only tools the agents call. None of them writes, orders or contacts anyone."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ration.events import EVENT_WINDOWS, events_in_horizon

from . import metrics
from .data import SERIES_KINDS, LeakageError
from .metrics import Context


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


_KIND = {"type": "string", "enum": list(SERIES_KINDS)}
_ITEM = {"type": "string", "description": "Product, ingredient, zone or 'staff'"}


def list_items(ctx: Context) -> dict:
    v = ctx.view
    return {
        "as_of": v.as_of.isoformat(),
        "horizon_weeks": ctx.forecasts.horizon_weeks,
        "provenance": v.provenance,
        "products": [
            {"name": p.name, "label": p.label, "minutes_per_unit": p.production_minutes_per_unit}
            for p in v.products.values()
        ],
        "ingredients": [
            {
                "name": i.name,
                "label": i.label,
                "unit": i.unit,
                "shelf_life_days": i.shelf_life_days,
                "storage_zone": i.storage_zone,
                "suppliers": list(i.suppliers),
            }
            for i in v.ingredients.values()
        ],
        "zones": list(v.storage_capacity().values),
        "forecast_errors": ctx.forecasts.errors,
    }


def get_forecast(ctx: Context, kind: str, item: str) -> dict:
    """The Timestral forecast for one series, with the last 12 measured weeks."""
    return ctx.require(kind, item).to_dict(actual_weeks=12)


def get_history(ctx: Context, kind: str, item: str, weeks: int = 12) -> dict:
    weeks = max(1, min(int(weeks), 104))
    rows = ctx.view.series(kind, item)
    if rows.empty:
        raise ValueError(f"no visible {kind} history for {item!r}")
    tail = rows.tail(weeks)
    return {
        "kind": kind,
        "item": item,
        "rows": [
            {"week_start": w.isoformat(), "value": round(float(x), 3)}
            for w, x in zip(tail["week_start"], tail["value"], strict=True)
        ],
    }


def get_event_calendar(ctx: Context) -> dict:
    as_of = ctx.view.as_of.date()
    horizon = ctx.forecasts.horizon_weeks
    found = events_in_horizon(as_of, horizon + 1)
    return {
        "as_of": as_of.isoformat(),
        "horizon_weeks": horizon,
        "events_in_horizon": [
            {
                "event": e["event"],
                "start": e["start"].isoformat(),
                "end": e["end"].isoformat(),
                "weeks_until_start": max(0, (e["start"] - as_of).days // 7),
            }
            for e in found
        ],
        "known_events": list(EVENT_WINDOWS),
        "note": "School holidays and the August closure are not in the calendar yet.",
    }


def measure_event_effect(ctx: Context, event: str, kind: str, item: str) -> dict:
    return metrics.event_effect(ctx, event, kind, item)


def get_stock(ctx: Context) -> dict:
    stock = ctx.stock_by_item()
    return {
        "as_of": ctx.view.as_of.isoformat(),
        "provenance": ctx.view.provenance.get("stock", "unknown"),
        "stock": [
            {"ingredient": name, "unit": ctx.view.ingredients[name].unit, **s}
            for name, s in stock.items()
        ],
        "capacity_kg_by_zone": ctx.view.storage_capacity().values,
    }


def get_finance(ctx: Context) -> dict:
    return dict(ctx.view.finance().values)


def get_staff(ctx: Context) -> dict:
    return dict(ctx.view.staff().values)


def list_metrics(ctx: Context) -> dict:
    return {
        name: {"item": what, "description": " ".join((doc or "").split())}
        for name, (_, what, doc) in metrics.CATALOG.items()
    }


def compute_metric(ctx: Context, metric: str, item: str) -> dict:
    return metrics.compute(ctx, metric, item)


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "list_items",
            "Products, ingredients, zones and data provenance.",
            _obj({}, []),
            list_items,
        ),
        Tool(
            "get_forecast",
            "Timestral forecast (P10/P50/P90 per week, 1..8) for a series, plus the last 12 "
            "measured weeks. kind: sales (units per product), usage (quantity per "
            "ingredient), price (EUR per unit of ingredient).",
            _obj({"kind": _KIND, "item": _ITEM}, ["kind", "item"]),
            get_forecast,
        ),
        Tool(
            "get_history",
            "Measured weekly values of a series (only data known at the decision instant).",
            _obj({"kind": _KIND, "item": _ITEM, "weeks": {"type": "integer"}}, ["kind", "item"]),
            get_history,
        ),
        Tool(
            "get_event_calendar",
            "Bakery events (galette, Christmas, Easter...) in the "
            "forecast horizon, with weeks until start.",
            _obj({}, []),
            get_event_calendar,
        ),
        Tool(
            "measure_event_effect",
            "Uplift of an event on a series in past years (event weeks vs the 4 weeks "
            "before), and how the current forecast compares in the upcoming event weeks.",
            _obj(
                {
                    "event": {"type": "string", "enum": list(EVENT_WINDOWS)},
                    "kind": _KIND,
                    "item": _ITEM,
                },
                ["event", "kind", "item"],
            ),
            measure_event_effect,
        ),
        Tool(
            "get_stock",
            "Current stock per ingredient and storage capacity per zone.",
            _obj({}, []),
            get_stock,
        ),
        Tool(
            "get_finance", "Cash, weekly purchase budget, carrying cost.", _obj({}, []), get_finance
        ),
        Tool(
            "get_staff",
            "Bakehouse hours, planned absences, extra-staff cost, hiring lead time.",
            _obj({}, []),
            get_staff,
        ),
        Tool(
            "list_metrics",
            "The metric catalog: name, what `item` is, description.",
            _obj({}, []),
            list_metrics,
        ),
        Tool(
            "compute_metric",
            "Compute one catalog metric for one item. Choose metrics that matter for your "
            "domain; you must justify each choice in your brief.",
            _obj(
                {"metric": {"type": "string", "enum": list(metrics.CATALOG)}, "item": _ITEM},
                ["metric", "item"],
            ),
            compute_metric,
        ),
    ]
}


def call_tool(ctx: Context, name: str, args: dict[str, Any]) -> dict:
    """Run a tool. Bad arguments come back as {"error": ...} so the model can retry.
    A leakage error is never swallowed: it stops the run."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool {name!r}"}
    if not isinstance(args, dict):
        return {"error": "arguments must be a JSON object"}
    try:
        return tool.fn(ctx, **args)
    except LeakageError:
        raise
    except Exception as exc:  # any tool failure goes back to the model, never kills the round
        return {"error": f"{type(exc).__name__}: {exc}"}
