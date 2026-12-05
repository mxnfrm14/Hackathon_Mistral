"""Catalog of deterministic metrics the agents choose from.

The LLM picks which metrics to compute and says why (CLAUDE.md: "each agent chooses which
metrics to measure and states why"); the arithmetic itself is plain Python, so every
number an agent quotes is reproducible and checked against tool outputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import fmean

from ration.events import EVENT_WINDOWS

from .data import VisibleData
from .forecasts import ForecastSet

DAY = timedelta(days=1)


@dataclass
class Context:
    view: VisibleData
    forecasts: ForecastSet

    # -- helpers shared by metrics and tools ---------------------------------------------
    def stock_by_item(self) -> dict[str, dict]:
        return {
            s.ingredient: {
                "quantity": s.quantity,
                "oldest_lot_age_days": s.oldest_lot_age_days,
                "is_fictional": s.is_fictional,
            }
            for s in self.view.stock()
        }

    def last_price(self, ingredient: str) -> float | None:
        rows = self.view.series("price", ingredient)
        return float(rows["value"].iloc[-1]) if len(rows) else None

    def require(self, kind: str, item: str):
        fc = self.forecasts.get(kind, item)
        if fc is None:
            known = self.view.items(kind)
            if item not in known:
                raise ValueError(f"unknown {kind} item {item!r}; known: {known}")
            why = self.forecasts.errors.get(f"{kind}:{item}")
            if why is None and self.forecasts.source.startswith("round1"):
                why = "not requested in round 1"
            raise ValueError(f"no forecast for {kind}:{item}: {why or 'not forecast'}")
        return fc


def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None or math.isnan(x) else round(x, nd)


# -- metrics ------------------------------------------------------------------------------
def need_vs_stock(ctx: Context, item: str) -> dict:
    """Usage forecast over the horizon minus current stock = quantity to buy (P50 and P90).

    The P90 figures are sums of weekly P90s: an upper bound of the P90 of the total, to be
    read as a conservative need, not as a quantile.
    """
    fc = ctx.require("usage", item)
    stock = ctx.stock_by_item().get(item, {}).get("quantity", 0.0)
    need50, need90 = sum(fc.p("p50")), sum(fc.p("p90"))
    weekly = [{"week": p["week"], "need_p50": p["p50"], "need_p90": p["p90"]} for p in fc.points]
    return {
        "unit": ctx.view.ingredients[item].unit,
        "stock": stock,
        "need_p50_horizon": _r(need50),
        "need_p90_horizon": _r(need90),
        "to_buy_p50": _r(max(0.0, need50 - stock)),
        "to_buy_p90": _r(max(0.0, need90 - stock)),
        "weekly": weekly,
    }


def cover_weeks(ctx: Context, item: str) -> dict:
    """How many forecast weeks the current stock covers (P50 usage, and P90 usage)."""
    fc = ctx.require("usage", item)
    stock = ctx.stock_by_item().get(item, {}).get("quantity", 0.0)

    def cover(path: list[float]) -> float:
        left = stock
        for i, need in enumerate(path):
            if need <= 0:
                continue
            if left < need:
                return i + left / need
            left -= need
        return float(len(path))

    return {
        "stock": stock,
        "cover_weeks_p50": _r(cover(fc.p("p50"))),
        "cover_weeks_p90": _r(cover(fc.p("p90"))),
    }


def expiry_risk(ctx: Context, item: str) -> dict:
    """Stock that the P50 usage will not consume before it expires."""
    ing = ctx.view.ingredients[item]
    fc = ctx.require("usage", item)
    st = ctx.stock_by_item().get(item, {})
    stock, age = st.get("quantity", 0.0), st.get("oldest_lot_age_days") or 0
    days_left = max(0, ing.shelf_life_days - age)
    usable, days = 0.0, days_left
    for p in fc.p("p50"):
        take = min(days, 7) / 7
        usable += p * take
        days -= 7
        if days <= 0:
            break
    at_risk = max(0.0, stock - usable)
    return {
        "shelf_life_days": ing.shelf_life_days,
        "oldest_lot_age_days": age,
        "days_left_on_oldest_lot": days_left,
        "usable_before_expiry_p50": _r(usable),
        "stock": stock,
        "at_risk": _r(at_risk),
        "at_risk_pct": _r(100 * at_risk / stock if stock else 0.0, 1),
        "max_weeks_to_buy_ahead": ing.shelf_life_days // 7,
    }


def zone_saturation(ctx: Context, item: str) -> dict:
    """Storage zone ("dry", "cold", "frozen") fill rate now, and free capacity in kg."""
    caps = ctx.view.storage_capacity().values
    if item not in caps:
        raise ValueError(f"unknown zone {item!r}; known: {list(caps)}")
    stock = ctx.stock_by_item()
    used = sum(
        stock.get(name, {}).get("quantity", 0.0) * ing.kg_per_unit
        for name, ing in ctx.view.ingredients.items()
        if ing.storage_zone == item
    )
    return {
        "zone": item,
        "capacity_kg": caps[item],
        "used_kg": _r(used),
        "free_kg": _r(caps[item] - used),
        "fill_pct": _r(100 * used / caps[item], 1),
        "ingredients": [n for n, i in ctx.view.ingredients.items() if i.storage_zone == item],
    }


def price_trend(ctx: Context, item: str) -> dict:
    """Forecast purchase price vs the last measured price."""
    fc = ctx.require("price", item)
    last = ctx.last_price(item)
    p50 = fc.p("p50")
    peak_i = max(range(len(p50)), key=p50.__getitem__)
    return {
        "last_price_eur": last,
        "p50_week_1": p50[0],
        "p50_peak": p50[peak_i],
        "p50_peak_week": peak_i + 1,
        "p90_peak": max(fc.p("p90")),
        "change_to_peak_pct": _r(100 * (p50[peak_i] / last - 1) if last else None, 1),
        "change_to_end_pct": _r(100 * (p50[-1] / last - 1) if last else None, 1),
    }


def price_vs_last_year(ctx: Context, item: str) -> dict:
    """Mean forecast price over the horizon vs the same weeks one year earlier."""
    fc = ctx.require("price", item)
    rows = ctx.view.series("price", item)
    by_week = dict(zip(rows["week_start"], rows["value"], strict=True))
    past = [
        by_week.get(date.fromisoformat(p["target_week"]) - timedelta(weeks=52)) for p in fc.points
    ]
    past = [p for p in past if p is not None]
    now = fmean(fc.p("p50"))
    return {
        "forecast_mean_p50": _r(now, 3),
        "same_weeks_last_year_mean": _r(fmean(past), 3) if past else None,
        "change_pct": _r(100 * (now / fmean(past) - 1), 1) if past else None,
    }


def early_buy_saving(ctx: Context, item: str) -> dict:
    """Buy each forecast week's need now at the last price vs at the P50 price of that
    week, net of carrying cost. Positive = buying early saves money."""
    price_fc, usage_fc = ctx.require("price", item), ctx.require("usage", item)
    last = ctx.last_price(item)
    carry = ctx.view.finance().values.get("carrying_cost_pct_per_week", 0.0) / 100
    shelf_weeks = ctx.view.ingredients[item].shelf_life_days // 7
    weeks = []
    for p, u in zip(price_fc.points, usage_fc.points, strict=True):
        k, qty = p["week"], u["p50"]
        gross = (p["p50"] - last) * qty
        carrying = last * qty * carry * k
        weeks.append(
            {
                "week": k,
                "qty_p50": qty,
                "price_p50": p["p50"],
                "gross_saving_eur": _r(gross),
                "carrying_cost_eur": _r(carrying),
                "net_saving_eur": _r(gross - carrying),
                "within_shelf_life": k <= shelf_weeks,
            }
        )
    feasible = [w for w in weeks if w["within_shelf_life"]]
    best = max(feasible, key=lambda w: w["net_saving_eur"], default=None)
    return {
        "last_price_eur": last,
        "carrying_cost_pct_per_week": carry * 100,
        "weeks": weeks,
        "best_week": best["week"] if best else None,
        "best_net_saving_eur": best["net_saving_eur"] if best else None,
        "total_net_saving_if_buy_all_now_eur": _r(sum(w["net_saving_eur"] for w in feasible)),
    }


def cash_committed(ctx: Context, item: str) -> dict:
    """Cost of buying the P50 need (minus stock) now, vs budget and cash."""
    need = need_vs_stock(ctx, item)
    last = ctx.last_price(item)
    if last is None:  # e.g. flour on the real data: costing it at 0 EUR would be a lie
        raise ValueError(f"no measured price for {item!r}: its cost cannot be computed")
    fin = ctx.view.finance().values
    cost = need["to_buy_p50"] * last
    budget, cash = fin.get("weekly_purchase_budget_eur"), fin.get("cash_available_eur")
    return {
        "to_buy_p50": need["to_buy_p50"],
        "last_price_eur": last,
        "cost_eur": _r(cost),
        "share_of_weekly_budget_pct": _r(100 * cost / budget, 1) if budget else None,
        "share_of_cash_pct": _r(100 * cost / cash, 1) if cash else None,
    }


def forecast_uncertainty(ctx: Context, item: str) -> dict:
    """Relative width of the P10-P90 band, per series kind available for the item."""
    out = {}
    for kind in ("sales", "usage", "price"):
        fc = ctx.forecasts.get(kind, item)
        if fc is None:
            continue
        widths = [(p["p90"] - p["p10"]) / p["p50"] for p in fc.points if p["p50"] > 0]
        out[kind] = {
            "mean_band_pct": _r(100 * fmean(widths), 1) if widths else None,
            "max_band_pct": _r(100 * max(widths), 1) if widths else None,
        }
    if not out:
        raise ValueError(f"no forecast for {item!r}")
    return out


def sales_trend(ctx: Context, item: str) -> dict:
    """Next 4 forecast weeks vs the last 4 measured weeks, and vs a year earlier."""
    fc = ctx.require("sales", item)
    actual = [a["value"] for a in fc.actuals]
    last4 = fmean(actual[-4:]) if actual else 0.0
    next4 = fmean(fc.p("p50")[:4])
    by_week = {a["week_start"]: a["value"] for a in fc.actuals}
    ly = [
        by_week.get((date.fromisoformat(p["target_week"]) - timedelta(weeks=52)).isoformat())
        for p in fc.points[:4]
    ]
    ly = [v for v in ly if v is not None]
    return {
        "last_4_weeks_mean": _r(last4, 1),
        "next_4_weeks_p50_mean": _r(next4, 1),
        "change_pct": _r(100 * (next4 / last4 - 1), 1) if last4 else None,
        "same_weeks_last_year_mean": _r(fmean(ly), 1) if ly else None,
    }


def staff_hours_gap(ctx: Context, item: str = "staff") -> dict:
    """Bakehouse hours needed by the sales forecast vs hours available, per week."""
    staff = ctx.view.staff().values
    hours = staff.get("weekly_production_hours", 0.0)
    absences = staff.get("absence_hours", {})
    weeks = []
    # Round 1 forecasts the bakehouse hours as one series (all articles x bake minutes).
    # Without it, hours are rebuilt from the product forecasts, which is only complete when
    # every product was forecast (the live-forecast path).
    bake = ctx.forecasts.get("bake_hours", "all")
    products = [
        (ctx.forecasts.get("sales", name), prod) for name, prod in ctx.view.products.items()
    ]
    products = [(fc, prod) for fc, prod in products if fc is not None]
    if bake is None and ctx.forecasts.source.startswith("round1"):
        raise ValueError(
            "no forecast for bake_hours:all: round 1 did not forecast the bakehouse hours "
            f"({ctx.forecasts.errors.get('bake_hours:all', 'not requested')})"
        )
    if bake is None and not products:
        raise ValueError("no sales forecast to derive the bakehouse hours from")
    for h in range(ctx.forecasts.horizon_weeks):
        need50 = need90 = 0.0
        target = None
        if bake is not None:
            pt = bake.points[h]
            target, need50, need90 = pt["target_week"], pt["p50"], pt["p90"]
        for fc, prod in [] if bake is not None else products:
            pt = fc.points[h]
            target = pt["target_week"]
            need50 += pt["p50"] * prod.production_minutes_per_unit / 60
            need90 += pt["p90"] * prod.production_minutes_per_unit / 60
        available = hours - absences.get(target, 0.0)
        weeks.append(
            {
                "week": h + 1,
                "target_week": target,
                "hours_needed_p50": _r(need50, 1),
                "hours_needed_p90": _r(need90, 1),
                "hours_available": _r(available, 1),
                "gap_p50": _r(max(0.0, need50 - available), 1),
                "gap_p90": _r(max(0.0, need90 - available), 1),
            }
        )
    cost = staff.get("extra_hourly_cost_eur", 0.0)
    total50 = sum(w["gap_p50"] for w in weeks)
    return {
        "weeks": weeks,
        "weeks_short_p50": [w["week"] for w in weeks if w["gap_p50"] > 0],
        "weeks_short_p90": [w["week"] for w in weeks if w["gap_p90"] > 0],
        "total_gap_hours_p50": _r(total50, 1),
        "extra_cost_p50_eur": _r(total50 * cost),
        "extra_hourly_cost_eur": cost,
        "hiring_lead_time_weeks": staff.get("hiring_lead_time_weeks"),
    }


def _event_weeks(event: str, year: int, weeks: list[date]) -> list[date]:
    start, end = EVENT_WINDOWS[event](year)
    return [w for w in weeks if start <= w + 6 * DAY and w <= end]


def event_effect(ctx: Context, event: str, kind: str, item: str) -> dict:
    """Past uplift of an event on a series (event weeks vs the 4 weeks before), and
    whether the current forecast shows a comparable level in the upcoming event weeks."""
    if event not in EVENT_WINDOWS:
        raise ValueError(f"unknown event {event!r}; known: {list(EVENT_WINDOWS)}")
    rows = ctx.view.series(kind, item)
    if rows.empty:
        raise ValueError(f"no visible {kind} history for {item!r}")
    by_week = dict(zip(rows["week_start"], rows["value"], strict=True))
    weeks = sorted(by_week)
    past = []
    for year in sorted({w.year for w in weeks}):
        ev = _event_weeks(event, year, weeks)
        if not ev or ev[-1] + 6 * DAY >= ctx.view.as_of.date():
            continue
        base = [by_week[w] for w in weeks if ev[0] - timedelta(weeks=4) <= w < ev[0]]
        ev_mean, base_mean = fmean(by_week[w] for w in ev), fmean(base) if base else None
        past.append(
            {
                "year": year,
                "event_weeks": [w.isoformat() for w in ev],
                "event_mean": _r(ev_mean),
                "baseline_mean": _r(base_mean),
                "uplift_ratio": _r(ev_mean / base_mean) if base_mean else None,
            }
        )
    out = {"event": event, "kind": kind, "item": item, "past_years": past}
    fc = ctx.forecasts.get(kind, item)
    if fc is not None:
        targets = [date.fromisoformat(p["target_week"]) for p in fc.points]
        upcoming = set()
        for year in {t.year for t in targets}:
            upcoming |= set(_event_weeks(event, year, targets))
        pts = [p for p in fc.points if date.fromisoformat(p["target_week"]) in upcoming]
        if pts:
            f_mean = fmean(p["p50"] for p in pts)
            last_ev = past[-1]["event_mean"] if past else None
            out["upcoming_forecast"] = {
                "weeks": [p["week"] for p in pts],
                "p50_mean": _r(f_mean),
                "p90_mean": _r(fmean(p["p90"] for p in pts)),
                "vs_last_event_mean_ratio": _r(f_mean / last_ev) if last_ev else None,
            }
        else:
            out["upcoming_forecast"] = None
    return out


CATALOG: dict[str, tuple[callable, str, str]] = {
    # name: (function, what `item` is, description)
    "need_vs_stock": (need_vs_stock, "ingredient", need_vs_stock.__doc__),
    "cover_weeks": (cover_weeks, "ingredient", cover_weeks.__doc__),
    "expiry_risk": (expiry_risk, "ingredient", expiry_risk.__doc__),
    "zone_saturation": (zone_saturation, "zone", zone_saturation.__doc__),
    "price_trend": (price_trend, "ingredient", price_trend.__doc__),
    "price_vs_last_year": (price_vs_last_year, "ingredient", price_vs_last_year.__doc__),
    "early_buy_saving": (early_buy_saving, "ingredient", early_buy_saving.__doc__),
    "cash_committed": (cash_committed, "ingredient", cash_committed.__doc__),
    "forecast_uncertainty": (forecast_uncertainty, "any item", forecast_uncertainty.__doc__),
    "sales_trend": (sales_trend, "product", sales_trend.__doc__),
    "staff_hours_gap": (staff_hours_gap, "'staff'", staff_hours_gap.__doc__),
}


def compute(ctx: Context, metric: str, item: str) -> dict:
    if metric not in CATALOG:
        raise ValueError(f"unknown metric {metric!r}; catalog: {list(CATALOG)}")
    fn = CATALOG[metric][0]
    return {"metric": metric, "item": item, **fn(ctx, item)}
