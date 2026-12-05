"""Read-only tools the agents can call.

Every tool is deterministic, takes a ``DataProvider`` plus JSON arguments, and returns
a JSON-serialisable dict. Tools never write anything and never place an order. A tool
error is returned to the model as ``{"error": ...}`` instead of raising, so the agent
can correct its call.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from .data import DataProvider, calendar_for_year, monday

EPISODE_PRICE_RISE = 0.08  # pre-registered (spec 6.2): P50 > +8% vs trailing 4-week mean
EPISODE_DEMAND_RISE = 0.50  # or demand P50 > +50% vs recent norm
N_PERMUTATIONS = 1000
N_BOOTSTRAP = 1000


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


PRODUCT = {"type": "string", "description": "Product id, e.g. 'poultry'"}
WEEKS = {"type": "integer", "minimum": 1, "maximum": 156, "description": "How many past weeks"}


def _check_product(dp: DataProvider, product: str) -> None:
    if product not in dp.products():
        raise ValueError(f"unknown product '{product}'. Known products: {dp.products()}")


# --------------------------------------------------------------------------- shared
def get_forecast(dp: DataProvider, product: str, variable: str) -> dict:
    _check_product(dp, product)
    return {"product": product, "variable": variable, "horizon": dp.forecast(product, variable)}


def get_product_constraints(dp: DataProvider, product: str) -> dict:
    p = dp.product_params(product)
    return {
        "product": product,
        "label": p.label,
        "shelf_life_days": p.shelf_life_days,
        "capacity_kg": p.capacity_kg,
        "supplier_alt": p.supplier_alt,
        "handling_min_per_kg": p.handling_min_per_kg,
    }


def get_calendar(dp: DataProvider, weeks: int = 8) -> dict:
    return {
        "as_of": dp.as_of.isoformat(),
        "weeks": dp.calendar(min(weeks, 8)),
        "note": "school holidays and closures are approximate synthetic data"
        if dp.is_synthetic
        else "",
    }


# --------------------------------------------------------------------------- yield
def get_purchase_history(dp: DataProvider, product: str, weeks: int = 12) -> dict:
    _check_product(dp, product)
    rows = dp.purchase_history(product, weeks)
    kg = [r["kg_purchased"] for r in rows]
    cost = [r["cost_eur"] for r in rows]
    return {
        "product": product,
        "rows": rows,
        "avg_weekly_kg": round(statistics.fmean(kg), 1) if kg else 0.0,
        "avg_unit_price_eur": round(sum(cost) / sum(kg), 2) if kg else 0.0,
    }


def get_finance_snapshot(dp: DataProvider) -> dict:
    return dp.finance()


def estimate_saving(
    dp: DataProvider, product: str, kg: float, buy_week: int, consume_week: int
) -> dict:
    """Buy ``kg`` in ``buy_week`` to cover what would otherwise be bought at spot in
    ``consume_week``. Net saving = price difference minus carrying cost."""
    _check_product(dp, product)
    if not (0 <= buy_week <= consume_week <= 7):
        raise ValueError("need 0 <= buy_week <= consume_week <= 7")
    fc = dp.forecast(product, "purchase_price_eur")
    fin = dp.finance()
    p = dp.product_params(product)
    buy, later = fc[buy_week], fc[consume_week]
    weeks_held = consume_week - buy_week
    carry = (
        kg
        * weeks_held
        * (
            buy["p50"] * fin["carrying_cost_pct_per_week"] / 100
            + fin["cold_storage_eur_per_kg_week"]
        )
    )
    gross_p50 = kg * (later["p50"] - buy["p50"])
    return {
        "product": product,
        "kg": kg,
        "buy_week": buy_week,
        "consume_week": consume_week,
        "weeks_held": weeks_held,
        "days_held": weeks_held * 7,
        "exceeds_shelf_life": weeks_held * 7 > p.shelf_life_days,
        "buy_price_p50": buy["p50"],
        "spot_price_p50_at_consumption": later["p50"],
        "cost_if_bought_early_eur": round(kg * buy["p50"], 2),
        "gross_saving_p50_eur": round(gross_p50, 2),
        "gross_saving_low_eur": round(kg * (later["p10"] - buy["p50"]), 2),
        "gross_saving_high_eur": round(kg * (later["p90"] - buy["p50"]), 2),
        "carrying_cost_eur": round(carry, 2),
        "net_saving_p50_eur": round(gross_p50 - carry, 2),
    }


# --------------------------------------------------------------------------- quality
def get_waste_history(dp: DataProvider, product: str, weeks: int = 12) -> dict:
    _check_product(dp, product)
    rows = dp.waste_history(product, weeks)
    bought = sum(r["kg_purchased"] for r in rows)
    wasted = sum(r["kg_wasted"] for r in rows)
    return {
        "product": product,
        "rows": rows,
        "total_kg_wasted": round(wasted, 1),
        "historical_waste_rate": round(wasted / bought, 3) if bought else 0.0,
    }


# --------------------------------------------------------------------------- storage
def get_stock_state(dp: DataProvider, product: str) -> dict:
    _check_product(dp, product)
    return dp.stock_state(product)


def get_capacity_forecast(dp: DataProvider, product: str) -> dict:
    """Projected stock if the merchant keeps their usual habit, and how many extra kg
    can be bought now given capacity and shelf life."""
    _check_product(dp, product)
    p = dp.product_params(product)
    stock = dp.stock_state(product)["stock_kg"]
    demand = dp.forecast(product, "demand_kg")
    habit = get_purchase_history(dp, product, 4)["avg_weekly_kg"]
    cal = {w["week"]: w for w in dp.calendar(len(demand))}
    rows, level = [], stock
    for d in demand:
        level = max(0.0, level + habit - d["p50"])
        rows.append(
            {
                "week": d["week"],
                "week_start": d["target_week"],
                "projected_stock_kg": round(level, 1),
                "occupancy_pct": round(100 * level / p.capacity_kg, 1),
                "stockout_risk_p90": d["p90"] > level + habit,
                "headroom_kg": round(p.capacity_kg - level, 1),
                "closed_days": cal[d["week"]]["closed_days"],
                "school_holidays": cal[d["week"]]["school_holidays"],
            }
        )
    shelf_weeks = max(1, p.shelf_life_days // 7)
    sellable_before_expiry = sum(d["p50"] for d in demand[:shelf_weeks]) - stock
    if p.shelf_life_days < 7:
        sellable_before_expiry = demand[0]["p50"] * p.shelf_life_days / 7 - stock
    return {
        "product": product,
        "current_stock_kg": stock,
        "capacity_kg": p.capacity_kg,
        "usual_weekly_purchase_kg": habit,
        "weeks": rows,
        "max_extra_kg_by_capacity_now": round(max(0.0, p.capacity_kg - stock - habit), 1),
        "max_extra_kg_by_shelf_life_now": round(max(0.0, sellable_before_expiry - habit), 1),
        "saturated_weeks": [r["week"] for r in rows if r["occupancy_pct"] >= 90],
    }


# --------------------------------------------------------------------------- market
def get_price_history(
    dp: DataProvider, product: str, channel: str = "metro", weeks: int = 12
) -> dict:
    _check_product(dp, product)
    rows = dp.price_history(product, channel, weeks)
    other = dp.price_history(product, "rungis" if channel == "metro" else "metro", weeks)
    spread = [a["price_eur"] - b["price_eur"] for a, b in zip(rows, other, strict=False)]
    return {
        "product": product,
        "channel": channel,
        "rows": rows,
        "avg_spread_vs_other_channel_eur": round(statistics.fmean(spread), 2) if spread else 0.0,
    }


def _event_weeks(product: str, years: list[int]) -> list[date]:
    out = []
    for y in years:
        for ev in calendar_for_year(y):
            if ev.kind == "holiday_event" and ev.price_uplift.get(product, 1.0) > 1.0:
                out.append(monday(ev.day))
    return out


def get_signal_validity(dp: DataProvider, product: str, lead_weeks: int = 4) -> dict:
    """Event study on known history: when a price episode is announced (calendar event
    with a known price uplift), does the price actually move between ``lead_weeks``
    before and the event week, compared with ordinary weeks? Bootstrap CI on the mean
    difference + permutation test. Verdict rule is pre-registered (spec 6.3)."""
    _check_product(dp, product)
    hist = dp.price_history(product, "metro", 156)
    prices = {date.fromisoformat(r["week_start"]): r["price_eur"] for r in hist}
    weeks = sorted(prices)
    moves = {}
    for w in weeks:
        before = w - timedelta(weeks=lead_weeks)
        if before in prices:
            moves[w] = prices[w] / prices[before] - 1
    years = sorted({w.year for w in weeks})
    ev_weeks = {w for w in _event_weeks(product, years) if w in moves}
    ev = [moves[w] for w in sorted(ev_weeks)]
    ordinary = [m for w, m in moves.items() if w not in ev_weeks]

    # current announcement (spec 6.2 episode rule) on the stub forecast
    fc_price = dp.forecast(product, "purchase_price_eur")
    fc_dem = dp.forecast(product, "demand_kg")
    trailing = statistics.fmean(r["price_eur"] for r in hist[-4:])
    dem_norm = statistics.fmean(r["kg_purchased"] for r in dp.purchase_history(product, 8)) / 1.1
    peak = max(fc_price, key=lambda r: r["p50"])
    price_rise = peak["p50"] / trailing - 1
    dem_peak = max(fc_dem, key=lambda r: r["p50"])
    dem_rise = dem_peak["p50"] / dem_norm - 1
    current = {
        "episode_announced": price_rise > EPISODE_PRICE_RISE or dem_rise > EPISODE_DEMAND_RISE,
        "trailing_4w_mean_price_eur": round(trailing, 2),
        "peak_week": peak["week"],
        "peak_price_p50_eur": peak["p50"],
        "price_rise_pct": round(100 * price_rise, 1),
        "demand_peak_week": dem_peak["week"],
        "demand_rise_pct": round(100 * dem_rise, 1),
    }

    if len(ev) < 2 or len(ordinary) < 10:
        return {
            "product": product,
            "n_events": len(ev),
            "verdict": "NONE",
            "reason": "not enough past announced episodes for this product",
            "current_signal": current,
        }

    diff = statistics.fmean(ev) - statistics.fmean(ordinary)
    rng = random.Random(f"signal:{product}:{dp.as_of}")
    boots = []
    for _ in range(N_BOOTSTRAP):
        e = [rng.choice(ev) for _ in ev]
        o = [rng.choice(ordinary) for _ in ordinary]
        boots.append(statistics.fmean(e) - statistics.fmean(o))
    boots.sort()
    lo, hi = boots[int(0.025 * N_BOOTSTRAP)], boots[int(0.975 * N_BOOTSTRAP) - 1]
    pool, k, extreme = ev + ordinary, len(ev), 0
    for _ in range(N_PERMUTATIONS):
        rng.shuffle(pool)
        if statistics.fmean(pool[:k]) - statistics.fmean(pool[k:]) >= diff:
            extreme += 1
    p_value = (extreme + 1) / (N_PERMUTATIONS + 1)
    ci_above_zero = lo > 0  # one-sided: we test that announced rises really happen
    if ci_above_zero and p_value < 0.10:
        verdict = "STRONG"
    elif ci_above_zero or p_value < 0.10:
        verdict = "WEAK"
    else:
        verdict = "NONE"
    return {
        "product": product,
        "n_events": len(ev),
        "lead_weeks": lead_weeks,
        "mean_move_event_pct": round(100 * statistics.fmean(ev), 1),
        "mean_move_ordinary_pct": round(100 * statistics.fmean(ordinary), 1),
        "diff_pct": round(100 * diff, 1),
        "ci95_pct": [round(100 * lo, 1), round(100 * hi, 1)],
        "p_value": round(p_value, 3),
        "verdict": verdict,
        "current_signal": current,
    }


# --------------------------------------------------------------------------- staffing
def get_staff_roster(dp: DataProvider) -> dict:
    return dp.staff_roster()


def estimate_staff_need(dp: DataProvider) -> dict:
    """Weekly workload (all products, P50 and P90 demand) vs available staff hours."""
    roster = dp.staff_roster()
    cal = dp.calendar(8)
    forecasts = {prod: dp.forecast(prod, "demand_kg") for prod in dp.products()}
    out = []
    for w in cal:
        h = w["week"]
        open_ratio = w["open_days"] / 6
        avail = (
            sum(
                e["weekly_hours"]
                for e in roster["employees"]
                if w["week_start"] not in e["leave_weeks"]
            )
            * open_ratio
        )
        on_leave = [e["role"] for e in roster["employees"] if w["week_start"] in e["leave_weeks"]]
        fixed = roster["fixed_hours_per_open_day"] * w["open_days"]
        load50 = fixed + sum(
            dp.product_params(p).handling_min_per_kg * fc[h]["p50"] / 60
            for p, fc in forecasts.items()
        )
        load90 = fixed + sum(
            dp.product_params(p).handling_min_per_kg * fc[h]["p90"] / 60
            for p, fc in forecasts.items()
        )
        n_present = len(roster["employees"]) - len(on_leave)
        overtime_cap = n_present * roster["max_overtime_hours_per_employee_week"]
        gap90 = max(0.0, load90 - avail)
        temp_hours = max(0.0, gap90 - overtime_cap)
        out.append(
            {
                "week": h,
                "week_start": w["week_start"],
                "open_days": w["open_days"],
                "events": [e["name"] for e in w["events"]],
                "on_leave": on_leave,
                "available_hours": round(avail, 1),
                "workload_hours_p50": round(load50, 1),
                "workload_hours_p90": round(load90, 1),
                "gap_hours_p50": round(max(0.0, load50 - avail), 1),
                "gap_hours_p90": round(gap90, 1),
                "overtime_capacity_hours": overtime_cap,
                "temp_hours_needed_p90": round(temp_hours, 1),
                "temp_cost_eur_p90": round(temp_hours * roster["temp_hourly_cost_eur"], 2),
                "temps_needed_p90": math.ceil(temp_hours / 35) if temp_hours else 0,
                "too_late_for_seasonal_contract": h
                < roster["hiring_lead_time_weeks"]["seasonal_contract"],
            }
        )
    return {"weeks": out, "hiring_lead_time_weeks": roster["hiring_lead_time_weeks"]}


# --------------------------------------------------------------------------- registry
_T = [
    Tool(
        "get_forecast",
        "8-week P10/P50/P90 forecast for one product (Timestral, or stub).",
        _obj(
            {
                "product": PRODUCT,
                "variable": {"type": "string", "enum": ["purchase_price_eur", "demand_kg"]},
            },
            ["product", "variable"],
        ),
        get_forecast,
    ),
    Tool(
        "get_product_constraints",
        "Shelf life, storage capacity and alternative supplier.",
        _obj({"product": PRODUCT}, ["product"]),
        get_product_constraints,
    ),
    Tool(
        "get_calendar",
        "Events (Christmas, Epiphanie, Chandeleur, Easter...), school "
        "holidays and shop closures for the next weeks.",
        _obj({"weeks": {"type": "integer", "minimum": 1, "maximum": 8}}, []),
        get_calendar,
    ),
    Tool(
        "get_purchase_history",
        "The merchant's own past purchases (kg, unit price, cost).",
        _obj({"product": PRODUCT, "weeks": WEEKS}, ["product"]),
        get_purchase_history,
    ),
    Tool(
        "get_finance_snapshot",
        "Cash, purchase budget, carrying cost and margin target.",
        _obj({}, []),
        get_finance_snapshot,
    ),
    Tool(
        "estimate_saving",
        "Net saving of buying kg early (buy_week) instead of at spot "
        "when consumed (consume_week), after carrying cost. Weeks are 0..7 from today.",
        _obj(
            {
                "product": PRODUCT,
                "kg": {"type": "number", "minimum": 0},
                "buy_week": {"type": "integer", "minimum": 0, "maximum": 7},
                "consume_week": {"type": "integer", "minimum": 0, "maximum": 7},
            },
            ["product", "kg", "buy_week", "consume_week"],
        ),
        estimate_saving,
    ),
    Tool(
        "get_waste_history",
        "Past purchased vs wasted kg and historical waste rate.",
        _obj({"product": PRODUCT, "weeks": WEEKS}, ["product"]),
        get_waste_history,
    ),
    Tool(
        "get_stock_state",
        "Current stock, capacity, occupancy and age of the oldest lot.",
        _obj({"product": PRODUCT}, ["product"]),
        get_stock_state,
    ),
    Tool(
        "get_capacity_forecast",
        "Projected stock per week under the usual purchasing habit, "
        "saturated weeks and max extra kg purchasable now (capacity and shelf life).",
        _obj({"product": PRODUCT}, ["product"]),
        get_capacity_forecast,
    ),
    Tool(
        "get_price_history",
        "Past weekly purchase prices for a channel and spread vs the other.",
        _obj(
            {
                "product": PRODUCT,
                "channel": {"type": "string", "enum": ["metro", "rungis"]},
                "weeks": WEEKS,
            },
            ["product"],
        ),
        get_price_history,
    ),
    Tool(
        "get_signal_validity",
        "Event study: is the announced price episode a reliable "
        "signal? Bootstrap CI, permutation p-value, STRONG/WEAK/NONE verdict, and the "
        "episode currently announced by the forecast.",
        _obj(
            {"product": PRODUCT, "lead_weeks": {"type": "integer", "minimum": 1, "maximum": 8}},
            ["product"],
        ),
        get_signal_validity,
    ),
    Tool(
        "get_staff_roster",
        "Employees, weekly hours, planned leave, temp costs, hiring lead times.",
        _obj({}, []),
        get_staff_roster,
    ),
    Tool(
        "estimate_staff_need",
        "Weekly workload (all products, P50/P90) vs available hours, "
        "overtime capacity and temps needed.",
        _obj({}, []),
        estimate_staff_need,
    ),
]
TOOLS: dict[str, Tool] = {t.name: t for t in _T}


def call_tool(dp: DataProvider, name: str, args: dict[str, Any]) -> dict:
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool '{name}'"}
    try:
        return tool.fn(dp, **(args or {}))
    except (ValueError, KeyError, TypeError) as exc:
        return {"error": str(exc)}
