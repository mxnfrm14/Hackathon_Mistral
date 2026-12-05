"""Round-1 tools exposed to the LLM agents (Mistral function calling).

Each tool is a thin wrapper: validate the arguments, call the existing series/calcs code and
return a JSON-serialisable dict. Every output carries `as_of`; NaN never reaches JSON (None).
Errors are raised as ValueError and turned into {"error": ...} by `call_tool`.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import pandas as pd

from ration import bakery
from ration.agents import calcs
from ration.agents.data import BakeryData
from ration.agents.runner import Tool
from ration.agents.series import build_series, catalog
from ration.events import EVENT_WINDOWS

MAX_WEEKS = 156

_INGREDIENT = {"type": "string", "enum": list(bakery.INGREDIENTS)}
_EVENT = {"type": "string", "enum": sorted(EVENT_WINDOWS)}
_TARGET = {
    "type": "string",
    "description": (
        f"An article group {sorted(bakery.ARTICLE_GROUPS)} or one mapped article name "
        "(see series_catalog)."
    ),
}


def _weeks_param(default: int, description: str = "Number of most recent weeks.") -> dict:
    return {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_WEEKS,
        "default": default,
        "description": description,
    }


def _object(properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties or {}, "required": required or []}


def _weeks(weeks: Any) -> int:
    try:
        n = int(weeks)
    except (TypeError, ValueError):
        raise ValueError(f"weeks must be an integer between 1 and {MAX_WEEKS}") from None
    return max(1, min(MAX_WEEKS, n))


def _json(obj: Any) -> Any:
    """Make `obj` strictly JSON-safe: NaN/inf -> None, dates/timestamps -> ISO, numpy -> python."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return None if obj is pd.NaT else obj.isoformat()
    if hasattr(obj, "item") and not isinstance(obj, (dict, list, tuple)):
        return _json(obj.item())
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    return str(obj)


def _out(ctx: BakeryData, **fields: Any) -> dict:
    return _json({"as_of": ctx.as_of.isoformat(), **fields})


def _resolve(target: str) -> tuple[str, ...]:
    try:
        return bakery.resolve_articles(target)
    except KeyError as exc:
        raise ValueError(exc.args[0]) from None


def _series_out(ctx: BakeryData, kind: str, target: str, weeks: int, **extra: Any) -> dict:
    s = build_series(ctx, kind, target)
    n = _weeks(weeks)
    return _out(
        ctx,
        kind=kind,
        target=target,
        unit=s.unit,
        weeks=[w.isoformat() for w in s.weeks[-n:]],
        values=s.values[-n:],
        unmapped_unit_share=s.unmapped_unit_share,
        simulated_share=s.simulated_share,
        **extra,
    )


# --- tools -----------------------------------------------------------------------------------


def series_catalog(ctx: BakeryData) -> dict:
    return _out(ctx, series=catalog(ctx), events=sorted(EVENT_WINDOWS))


def sales_history(ctx: BakeryData, target: str, weeks: int = 12) -> dict:
    articles = _resolve(target)
    s = build_series(ctx, "article_units", target)
    n = _weeks(weeks)
    return _out(
        ctx,
        target=target,
        articles=list(articles),
        unit="units",
        weeks=[w.isoformat() for w in s.weeks[-n:]],
        units=s.values[-n:],
        simulated_share=s.simulated_share,
    )


def ingredient_need(ctx: BakeryData, ingredient: str, weeks: int = 12) -> dict:
    return _series_out(
        ctx, "ingredient_kg", ingredient, weeks, assumption_note=bakery.ASSUMPTION_NOTE
    )


def bake_hours(ctx: BakeryData, weeks: int = 12) -> dict:
    return _series_out(
        ctx,
        "bake_hours",
        "all",
        weeks,
        assumption_note=bakery.ASSUMPTION_NOTE,
        bake_minutes_note=bakery.BAKE_MINUTES_NOTE,
    )


def bake_hours_vs_roster(ctx: BakeryData) -> dict:
    hours = build_series(ctx, "bake_hours", "all")
    res = calcs.bake_hours_vs_roster(hours, ctx.as_of, weeks_ahead=8)
    return _out(
        ctx,
        **res,
        assumption_note=bakery.ASSUMPTION_NOTE,
        bake_minutes_note=bakery.BAKE_MINUTES_NOTE,
        fictional_note=bakery.FICTIONAL_NOTE,
    )


def price_history(ctx: BakeryData, ingredient: str, weeks: int = 12) -> dict:
    return _series_out(ctx, "ingredient_price", ingredient, weeks)


def price_episodes(ctx: BakeryData, ingredient: str, weeks: int = 52) -> dict:
    prices = ctx.weekly_prices(ingredient)
    if not prices.empty:
        prices = prices[prices["week_start"] <= prices["observed_on"].max()]
    res = calcs.price_episodes(prices, _weeks(weeks)) if not prices.empty else {}
    return _out(ctx, ingredient=ingredient, price_unit=ctx.price_unit(ingredient), **res)


def _last_price(ctx: BakeryData, ingredient: str) -> tuple[float, str]:
    if ctx.price_unit(ingredient) != "EUR/kg":
        raise ValueError(
            f"no EUR/kg price for {ingredient!r} (price unit: {ctx.price_unit(ingredient)}): "
            "a carrying cost cannot be computed"
        )
    prices = ctx.weekly_prices(ingredient).dropna(subset=["price_eur_per_kg"])
    if prices.empty:
        raise ValueError(f"no price known for {ingredient!r} at as_of")
    last = prices.iloc[-1]
    return float(last["price_eur_per_kg"]), pd.Timestamp(last["observed_on"]).date().isoformat()


def carrying_cost(ctx: BakeryData, ingredient: str, kg: float, weeks_held: float) -> dict:
    price, observed_on = _last_price(ctx, ingredient)
    if kg < 0 or weeks_held < 0:
        raise ValueError("kg and weeks_held must be >= 0")
    res = calcs.simple_carrying_cost(float(kg), price, weeks_held)
    return _out(
        ctx,
        ingredient=ingredient,
        kg=float(kg),
        weeks_held=weeks_held,
        price_eur_per_kg=price,
        price_observed_on=observed_on,
        price_unit="EUR/kg",
        **res,
    )


def days_of_cover(ctx: BakeryData, ingredient: str) -> dict:
    if ingredient not in bakery.INGREDIENTS:
        raise ValueError(f"unknown ingredient {ingredient!r}; valid: {list(bakery.INGREDIENTS)}")
    stock = ctx.stock_levels()[ingredient]
    need = build_series(ctx, "ingredient_kg", ingredient)
    res = calcs.days_of_cover(stock["kg"], need.values, bakery.SHELF_LIFE_DAYS[ingredient])
    extra = {"fictional_note": bakery.FICTIONAL_NOTE} if stock["is_fictional"] else {}
    return _out(
        ctx,
        ingredient=ingredient,
        stock_kg=stock["kg"],
        stock_issued_at=stock["issued_at"],
        stock_is_fictional=stock["is_fictional"],
        stock_source=stock["source"],
        **res,
        assumption_note=bakery.ASSUMPTION_NOTE,
        **extra,
    )


def event_uplift(ctx: BakeryData, event: str, target: str) -> dict:
    res = calcs.event_uplift(ctx, event, _resolve(target))
    return _out(ctx, target=target, **res)


def calendar(ctx: BakeryData, weeks: int = 8) -> dict:
    n = _weeks(weeks)
    return _out(ctx, horizon_weeks=n, events=calcs.upcoming_events(ctx.as_of, n))


ROUND1_TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "series_catalog",
            "List every series you can request (kind, valid targets, unit, last known week) and "
            "the event names. Call first to see what exists.",
            _object(),
            series_catalog,
        ),
        Tool(
            "sales_history",
            "Weekly units sold for an article group or one mapped article, with the share of "
            "simulated sales. Use to see trend, level and seasonality of demand.",
            _object({"target": _TARGET, "weeks": _weeks_param(12)}, ["target"]),
            sales_history,
        ),
        Tool(
            "ingredient_need",
            "Weekly kg of an ingredient needed, derived from sales x recipes (assumption-based). "
            "Use to size purchases; check unmapped_unit_share for sales not covered.",
            _object({"ingredient": _INGREDIENT, "weeks": _weeks_param(12)}, ["ingredient"]),
            ingredient_need,
        ),
        Tool(
            "bake_hours",
            "Weekly oven/bake hours needed, derived from sales x bake minutes (estimates). "
            "Use for workload and staffing questions.",
            _object({"weeks": _weeks_param(12)}),
            bake_hours,
        ),
        Tool(
            "bake_hours_vs_roster",
            "Next 8 weeks of baker capacity (fictional roster, leave weeks) versus the bake "
            "hours needed at the same time last year. Positive gap_hours = shortage.",
            _object(),
            bake_hours_vs_roster,
        ),
        Tool(
            "price_history",
            "Weekly purchase price of an ingredient (EUR/kg; flour is an index, not EUR). "
            "Use to see price level and trend.",
            _object({"ingredient": _INGREDIENT, "weeks": _weeks_param(12)}, ["ingredient"]),
            price_history,
        ),
        Tool(
            "price_episodes",
            "Weeks where the price rose more than 8% above the mean of the 4 previous weeks. "
            "Use to judge price volatility and whether the latest week is an episode.",
            _object({"ingredient": _INGREDIENT, "weeks": _weeks_param(52)}, ["ingredient"]),
            price_episodes,
        ),
        Tool(
            "carrying_cost",
            "Cost in EUR of holding kg of an ingredient for weeks_held weeks, at the last known "
            "price. Not available for flour (no EUR price).",
            _object(
                {
                    "ingredient": _INGREDIENT,
                    "kg": {"type": "number", "minimum": 0},
                    "weeks_held": {"type": "number", "minimum": 0},
                },
                ["ingredient", "kg", "weeks_held"],
            ),
            carrying_cost,
        ),
        Tool(
            "days_of_cover",
            "Days the current stock lasts at the recent need, versus shelf life (stock is "
            "fictional unless entered). Use to spot stock-outs and spoilage risk.",
            _object({"ingredient": _INGREDIENT}, ["ingredient"]),
            days_of_cover,
        ),
        Tool(
            "event_uplift",
            "Past sales uplift during an event (event weeks vs the 4 clean weeks before), per "
            "year, for an article group or article. Use to anticipate events.",
            _object({"event": _EVENT, "target": _TARGET}, ["event", "target"]),
            event_uplift,
        ),
        Tool(
            "calendar",
            "Events (holidays, galette season, etc.) starting within the next weeks. Call to "
            "anticipate demand peaks.",
            _object({"weeks": _weeks_param(8, "Horizon in weeks.")}),
            calendar,
        ),
    ]
}
