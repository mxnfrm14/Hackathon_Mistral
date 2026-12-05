"""Data access for the agents.

``DataProvider`` is the interface the tools call. ``SyntheticDataProvider`` is the
seeded plan B (spec section 9): it never needs a network call, and everything it
returns is labelled ``is_synthetic``. A ClickHouse-backed provider will implement the
same interface once the schema exists (TODO(clickhouse)).

Anti-leakage: a provider is built for one decision time ``as_of`` (Monday 06:00 UTC of
the decision week). History only covers weeks that started *before* the decision week,
and forecasts are computed from that history only.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Protocol

SEED = 42
HISTORY_START = date(2023, 1, 2)  # a Monday
SERIES_END = date(2028, 12, 25)
HORIZON_WEEKS = 8


def monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def easter(year: int) -> date:
    """Anonymous Gregorian algorithm."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return date(year, month, day)


@dataclass(frozen=True)
class ProductParams:
    product: str
    label: str
    shelf_life_days: int
    capacity_kg: float
    base_price_eur: float
    base_demand_kg: float
    price_volatility: float
    handling_min_per_kg: float  # staff minutes needed to prepare and sell one kg
    supplier_alt: str
    hist_waste_rate: float  # share of purchased kg lost, merchant's own history


PRODUCTS: dict[str, ProductParams] = {
    p.product: p
    for p in [
        ProductParams(
            "poultry", "Volaille", 10, 600, 6.5, 120, 0.04, 6.0, "Rungis - volailler B", 0.05
        ),
        ProductParams(
            "smoked_salmon",
            "Saumon fumé",
            21,
            150,
            28.0,
            25,
            0.05,
            8.0,
            "Metro - marque distributeur",
            0.04,
        ),
        ProductParams(
            "strawberries", "Fraises", 4, 200, 5.0, 60, 0.12, 3.0, "Rungis - producteur local", 0.15
        ),
        ProductParams("butter", "Beurre", 60, 300, 9.0, 40, 0.03, 1.0, "Metro - beurre AOP", 0.01),
        ProductParams("eggs", "Oeufs", 28, 400, 3.5, 80, 0.03, 1.0, "Rungis - coopérative", 0.02),
        ProductParams(
            "flour", "Farine", 180, 1000, 1.2, 100, 0.02, 0.2, "Metro - minoterie", 0.005
        ),
    ]
}


@dataclass(frozen=True)
class CalendarEvent:
    name: str
    day: date
    kind: str  # 'holiday_event' | 'school_holiday' | 'closure'
    demand_uplift: dict[str, float] = field(default_factory=dict)  # product -> multiplier
    price_uplift: dict[str, float] = field(default_factory=dict)
    end: date | None = None


def calendar_for_year(year: int) -> list[CalendarEvent]:
    """French retail calendar. Event dates are exact; school holidays and closures are
    simplified synthetic approximations (TODO(data): load the real zone calendar and
    the merchant's own closing days)."""
    e = easter(year)
    last_may_sunday = max(
        date(year, 5, d) for d in range(25, 32) if date(year, 5, d).weekday() == 6
    )
    mothers_day = (
        last_may_sunday
        if last_may_sunday != e + timedelta(days=49)
        else last_may_sunday + timedelta(days=7)
    )
    return [
        CalendarEvent(
            "Epiphanie (galette des rois)",
            date(year, 1, 6),
            "holiday_event",
            {"butter": 2.4, "flour": 1.5, "eggs": 1.4},
            {"butter": 1.12},
        ),
        CalendarEvent(
            "Chandeleur (crêpes)",
            date(year, 2, 2),
            "holiday_event",
            {"eggs": 2.0, "flour": 1.8, "butter": 1.4},
            {"eggs": 1.10},
        ),
        CalendarEvent(
            "Saint-Valentin",
            date(year, 2, 14),
            "holiday_event",
            {"smoked_salmon": 1.3, "strawberries": 1.4},
            {},
        ),
        CalendarEvent(
            "Pâques",
            e,
            "holiday_event",
            {"eggs": 1.8, "poultry": 1.3, "butter": 1.2},
            {"eggs": 1.08},
        ),
        CalendarEvent(
            "Fête des mères",
            mothers_day,
            "holiday_event",
            {"strawberries": 1.4, "smoked_salmon": 1.2},
            {"strawberries": 1.1},
        ),
        CalendarEvent(
            "Noël",
            date(year, 12, 25),
            "holiday_event",
            {"poultry": 3.0, "smoked_salmon": 3.2, "butter": 1.5},
            {"poultry": 1.30, "smoked_salmon": 1.35},
        ),
        CalendarEvent(
            "Réveillon du nouvel an",
            date(year, 12, 31),
            "holiday_event",
            {"smoked_salmon": 2.5, "poultry": 1.6},
            {"smoked_salmon": 1.25},
        ),
        # School holidays (approximate, zone-agnostic). Urban shop: customers leave.
        CalendarEvent(
            "Vacances d'hiver", date(year, 2, 14), "school_holiday", end=date(year, 3, 1)
        ),
        CalendarEvent(
            "Vacances de printemps", date(year, 4, 11), "school_holiday", end=date(year, 4, 26)
        ),
        CalendarEvent("Vacances d'été", date(year, 7, 4), "school_holiday", end=date(year, 8, 31)),
        CalendarEvent(
            "Vacances de la Toussaint", date(year, 10, 17), "school_holiday", end=date(year, 11, 2)
        ),
        CalendarEvent(
            "Vacances de Noël", date(year, 12, 19), "school_holiday", end=date(year + 1, 1, 3)
        ),
        # Merchant closures (synthetic).
        CalendarEvent("Fermeture Noël", date(year, 12, 25), "closure", end=date(year, 12, 25)),
        CalendarEvent("Fermeture jour de l'an", date(year, 1, 1), "closure", end=date(year, 1, 1)),
        CalendarEvent("Fermeture 1er mai", date(year, 5, 1), "closure", end=date(year, 5, 1)),
        CalendarEvent("Congés annuels", date(year, 8, 10), "closure", end=date(year, 8, 23)),
    ]


def _overlap_days(week: date, start: date, end: date) -> int:
    week_end = week + timedelta(days=6)
    lo, hi = max(week, start), min(week_end, end)
    return max(0, (hi - lo).days + 1)


def week_context(week: date) -> dict:
    """Events, school holidays and closures touching the week starting ``week``."""
    events, holidays, closed_days = [], [], 0
    for year in {week.year - 1, week.year, week.year + 1}:
        for ev in calendar_for_year(year):
            end = ev.end or ev.day
            days = _overlap_days(week, ev.day, end)
            if ev.kind == "holiday_event":
                # demand is pulled into the event week and the week before it
                if week <= ev.day <= week + timedelta(days=6):
                    events.append((ev, 1.0))
                elif week + timedelta(days=7) <= ev.day <= week + timedelta(days=13):
                    events.append((ev, 0.4))
            elif days and ev.kind == "school_holiday":
                holidays.append(ev.name)
            elif days and ev.kind == "closure":
                closed_days += days
    return {"events": events, "school_holidays": holidays, "closed_days": min(closed_days, 6)}


def _seasonal_multipliers(product: str, week: date) -> tuple[float, float]:
    """(demand multiplier, price multiplier) for a week, before noise."""
    ctx = week_context(week)
    demand, price = 1.0, 1.0
    for ev, weight in ctx["events"]:
        demand *= 1 + (ev.demand_uplift.get(product, 1.0) - 1) * weight
        price *= 1 + (ev.price_uplift.get(product, 1.0) - 1) * weight
    # price rises are announced and build up over the 4 weeks before Christmas
    days_to_xmas = (date(week.year, 12, 25) - week).days
    xmas = next((e for e in calendar_for_year(week.year) if e.name == "Noël"), None)
    if xmas and 7 <= days_to_xmas <= 35:
        ramp = (35 - days_to_xmas) / 28
        price *= 1 + (xmas.price_uplift.get(product, 1.0) - 1) * 0.6 * ramp
    if product == "strawberries":  # spring/summer season, cheap and plentiful in May-June
        doy = week.timetuple().tm_yday
        season = math.exp(-(((doy - 150) / 45) ** 2))
        demand *= 0.4 + 1.6 * season
        price *= 1.6 - 0.8 * season
    if ctx["school_holidays"] and not any(e.name.startswith("Noël") for e, _ in ctx["events"]):
        demand *= 0.85
    demand *= (7 - ctx["closed_days"]) / 7
    return demand, price


class DataProvider(Protocol):
    as_of: date
    is_synthetic: bool

    def products(self) -> list[str]: ...
    def product_params(self, product: str) -> ProductParams: ...
    def price_history(self, product: str, channel: str, weeks: int) -> list[dict]: ...
    def purchase_history(self, product: str, weeks: int) -> list[dict]: ...
    def forecast(self, product: str, variable: str) -> list[dict]: ...
    def stock_state(self, product: str) -> dict: ...
    def waste_history(self, product: str, weeks: int) -> list[dict]: ...
    def calendar(self, weeks: int) -> list[dict]: ...
    def finance(self) -> dict: ...
    def staff_roster(self) -> dict: ...


class SyntheticDataProvider:
    """Seeded, offline provider. Every number it returns is synthetic."""

    is_synthetic = True

    def __init__(self, as_of: date, seed: int = SEED):
        self.as_of = monday(as_of)
        self.seed = seed
        self._series: dict[str, list[dict]] = {}

    # -- generation ------------------------------------------------------------------
    def _full_series(self, product: str) -> list[dict]:
        if product in self._series:
            return self._series[product]
        p = PRODUCTS[product]
        rng = random.Random(f"{self.seed}:{product}")
        rows, week, ar = [], HISTORY_START, 0.0
        while week <= SERIES_END:
            d_mult, p_mult = _seasonal_multipliers(product, week)
            ar = 0.6 * ar + rng.gauss(0, p.price_volatility)
            metro = p.base_price_eur * p_mult * (1 + ar)
            rungis = metro * (0.94 + rng.gauss(0, 0.02))
            demand = max(0.0, p.base_demand_kg * d_mult * (1 + rng.gauss(0, 0.12)))
            rows.append(
                {
                    "week_start": week,
                    "price_metro": round(metro, 2),
                    "price_rungis": round(rungis, 2),
                    "demand_kg": round(demand, 1),
                }
            )
            week += timedelta(days=7)
        self._series[product] = rows
        return rows

    def _known(self, product: str) -> list[dict]:
        """Rows whose week started before the decision week (anti-leakage)."""
        return [r for r in self._full_series(product) if r["week_start"] < self.as_of]

    # -- interface -------------------------------------------------------------------
    def products(self) -> list[str]:
        return list(PRODUCTS)

    def product_params(self, product: str) -> ProductParams:
        if product not in PRODUCTS:
            raise KeyError(f"unknown product: {product}")
        return PRODUCTS[product]

    def price_history(self, product: str, channel: str = "metro", weeks: int = 12) -> list[dict]:
        key = "price_metro" if channel == "metro" else "price_rungis"
        return [
            {
                "week_start": r["week_start"].isoformat(),
                "price_eur": r[key],
                "channel": channel,
                "is_synthetic": 1,
            }
            for r in self._known(product)[-weeks:]
        ]

    def purchase_history(self, product: str, weeks: int = 12) -> list[dict]:
        """The merchant's habit (stand-in for the Excel): buys last week's demand plus
        a 10% buffer, at the Metro price."""
        known = self._known(product)
        out = []
        for prev, cur in zip(known[-weeks - 1 : -1], known[-weeks:], strict=False):
            kg = round(prev["demand_kg"] * 1.1, 1)
            out.append(
                {
                    "week_start": cur["week_start"].isoformat(),
                    "kg_purchased": kg,
                    "unit_price_eur": cur["price_metro"],
                    "cost_eur": round(kg * cur["price_metro"], 2),
                    "is_synthetic": 1,
                }
            )
        return out

    def forecast(self, product: str, variable: str) -> list[dict]:
        """Stub forecast built only from known history (TODO(starter-kit): Timestral).

        P50 = recent level x seasonal ratio observed on the same weeks in past years.
        P10/P90 from the spread of those past ratios."""
        if variable not in ("purchase_price_eur", "demand_kg"):
            raise ValueError("variable must be 'purchase_price_eur' or 'demand_kg'")
        key = "price_metro" if variable == "purchase_price_eur" else "demand_kg"
        known = self._known(product)
        by_week = {r["week_start"]: r[key] for r in known}
        level_now = statistics.fmean(r[key] for r in known[-4:])
        out = []
        for h in range(HORIZON_WEEKS):
            target = self.as_of + timedelta(weeks=h)
            ratios = []
            for years_back in (1, 2):
                past_target = monday(target - timedelta(days=364 * years_back))
                past_now = monday(self.as_of - timedelta(days=364 * years_back))
                base = [by_week.get(past_now - timedelta(weeks=k)) for k in range(1, 5)]
                base = [b for b in base if b]
                if past_target in by_week and base:
                    ratios.append(by_week[past_target] / statistics.fmean(base))
            ratio = statistics.fmean(ratios) if ratios else 1.0
            spread = (statistics.pstdev(ratios) if len(ratios) > 1 else 0.05) + 0.04 + 0.01 * h
            p50 = level_now * ratio
            out.append(
                {
                    "week": h,
                    "target_week": target.isoformat(),
                    "p10": round(p50 * (1 - 1.28 * spread), 2),
                    "p50": round(p50, 2),
                    "p90": round(p50 * (1 + 1.28 * spread), 2),
                    "source": "synthetic_stub",
                    "issued_at": f"{self.as_of.isoformat()}T06:00:00Z",
                }
            )
        return out

    def stock_state(self, product: str) -> dict:
        p = self.product_params(product)
        rng = random.Random(f"{self.seed}:{product}:stock:{self.as_of}")
        last = self._known(product)[-1]
        stock = last["demand_kg"] * min(1.0, p.shelf_life_days / 7) * rng.uniform(0.3, 0.8)
        # oldest stock age is what limits how long it can still wait on the shelf
        oldest_age = min(p.shelf_life_days - 1, rng.randint(0, max(0, p.shelf_life_days // 2)))
        return {
            "product": product,
            "stock_kg": round(stock, 1),
            "capacity_kg": p.capacity_kg,
            "occupancy_pct": round(100 * stock / p.capacity_kg, 1),
            "oldest_lot_age_days": oldest_age,
            "as_of": self.as_of.isoformat(),
            "is_synthetic": 1,
        }

    def waste_history(self, product: str, weeks: int = 12) -> list[dict]:
        p = self.product_params(product)
        rng = random.Random(f"{self.seed}:{product}:waste")
        out = []
        for row in self.purchase_history(product, weeks):
            rate = max(0.0, p.hist_waste_rate * rng.uniform(0.5, 1.6))
            out.append(
                {
                    "week_start": row["week_start"],
                    "kg_purchased": row["kg_purchased"],
                    "kg_wasted": round(row["kg_purchased"] * rate, 1),
                    "waste_rate": round(rate, 3),
                    "is_synthetic": 1,
                }
            )
        return out

    def calendar(self, weeks: int = HORIZON_WEEKS) -> list[dict]:
        out = []
        for h in range(weeks):
            week = self.as_of + timedelta(weeks=h)
            ctx = week_context(week)
            out.append(
                {
                    "week": h,
                    "week_start": week.isoformat(),
                    "events": [
                        {
                            "name": ev.name,
                            "date": ev.day.isoformat(),
                            "in_this_week": w == 1.0,
                            "demand_uplift": ev.demand_uplift,
                            "price_uplift": ev.price_uplift,
                        }
                        for ev, w in ctx["events"]
                    ],
                    "school_holidays": ctx["school_holidays"],
                    "closed_days": ctx["closed_days"],
                    "open_days": 6 - min(6, ctx["closed_days"]),
                }
            )
        return out

    def finance(self) -> dict:
        return {
            "cash_available_eur": 18000.0,
            "weekly_purchase_budget_eur": 7000.0,
            "max_single_order_eur": 4000.0,
            "carrying_cost_pct_per_week": 0.6,  # cost of capital + insurance, % of value
            "cold_storage_eur_per_kg_week": 0.05,
            "gross_margin_target_pct": 35.0,
            "selling_price_markup": 1.6,
            "is_synthetic": 1,
        }

    def staff_roster(self) -> dict:
        employees = [
            {"role": "manager", "weekly_hours": 45, "leave_weeks": ["2027-01-04"]},
            {"role": "butcher_poultry_counter", "weekly_hours": 35, "leave_weeks": ["2026-12-28"]},
            {"role": "fish_counter", "weekly_hours": 35, "leave_weeks": []},
            {
                "role": "sales_assistant_1",
                "weekly_hours": 35,
                "leave_weeks": ["2026-12-21", "2026-12-28"],
            },
            {"role": "sales_assistant_2", "weekly_hours": 24, "leave_weeks": []},
        ]
        return {
            "employees": employees,
            "fixed_hours_per_open_day": 21.0,  # opening, cleaning, cash desk, other products
            "temp_hourly_cost_eur": 23.0,
            "overtime_hourly_cost_eur": 27.0,
            "max_overtime_hours_per_employee_week": 8,
            "hiring_lead_time_weeks": {"temp_agency": 1, "seasonal_contract": 3, "permanent": 8},
            "is_synthetic": 1,
        }
