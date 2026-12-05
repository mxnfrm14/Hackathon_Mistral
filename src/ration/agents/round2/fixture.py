"""SYNTHETIC bakery provider, used until the data workstream delivers the real one.

Every number here is invented and labelled so (`provenance()`). It exists so that the
agents, tests and demo run end to end; it validates the plumbing, not the business.

Shape mirrors the real data we expect: weekly sales from Jan 2021 to Sep 2022 (the span of
the Kaggle French Bakery dataset), ingredient usage derived from sales, Metro/Rungis-like
prices, fictional stock. Weekly rows are published the Monday after their week, 06:00 UTC.
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta

import pandas as pd

from ration.events import EVENT_WINDOWS
from ration.forecast.base import as_utc

from .data import Ingredient, Product, Snapshot, StockLevel

SEED = 42
FIRST_WEEK = date(2021, 1, 4)
LAST_WEEK = date(2022, 9, 26)

PRODUCTS = [
    Product("baguette", "Baguette tradition", 0.6),
    Product("croissant", "Croissant", 1.5),
    Product("pain_au_chocolat", "Pain au chocolat", 1.6),
    Product("galette_des_rois", "Galette des rois (6 parts)", 12.0),
    Product("buche_noel", "Bûche de Noël (6 parts)", 18.0),
]

INGREDIENTS = [
    Ingredient("flour", "Farine T65", "kg", 180, "dry", 1.0, ("Metro",)),
    Ingredient("butter", "Beurre AOP", "kg", 60, "cold", 1.0, ("Metro", "Rungis")),
    Ingredient("eggs", "Oeufs", "unit", 28, "cold", 0.06, ("Rungis",)),
    Ingredient("sugar", "Sucre", "kg", 365, "dry", 1.0, ("Metro",)),
    Ingredient("chocolate", "Chocolat noir", "kg", 270, "dry", 1.0, ("Metro",)),
    Ingredient("almond_powder", "Poudre d'amande", "kg", 120, "dry", 1.0, ("Metro",)),
    Ingredient("cream", "Crème fraîche", "l", 10, "cold", 1.0, ("Rungis",)),
]

# Quantity of each ingredient per unit sold (fixture-internal; the real provider will
# deliver usage directly).
_RECIPES = {
    "baguette": {"flour": 0.16},
    "croissant": {"flour": 0.035, "butter": 0.02, "eggs": 0.1, "sugar": 0.004},
    "pain_au_chocolat": {"flour": 0.035, "butter": 0.02, "chocolate": 0.008, "eggs": 0.1},
    "galette_des_rois": {
        "flour": 0.15,
        "butter": 0.2,
        "almond_powder": 0.12,
        "eggs": 3.0,
        "sugar": 0.1,
    },
    "buche_noel": {
        "flour": 0.08,
        "butter": 0.1,
        "eggs": 4.0,
        "sugar": 0.15,
        "chocolate": 0.12,
        "cream": 0.3,
    },
}
_BASE_UNITS = {
    "baguette": 2600,
    "croissant": 900,
    "pain_au_chocolat": 800,
    "galette_des_rois": 0,
    "buche_noel": 0,
}
_BASE_PRICE = {
    "flour": 0.62,
    "butter": 7.4,
    "eggs": 0.21,
    "sugar": 1.05,
    "chocolate": 9.8,
    "almond_powder": 11.5,
    "cream": 4.1,
}


def _overlap_days(week: date, start: date, end: date) -> int:
    lo, hi = max(week, start), min(week + timedelta(days=6), end)
    return max(0, (hi - lo).days + 1)


def _event_days(week: date, event: str) -> int:
    return sum(_overlap_days(week, *EVENT_WINDOWS[event](y)) for y in {week.year, week.year + 1})


def _weeks() -> list[date]:
    out, w = [], FIRST_WEEK
    while w <= LAST_WEEK:
        out.append(w)
        w += timedelta(days=7)
    return out


def _published(week: date) -> pd.Timestamp:
    """A week's figures are known the Monday after it, 06:00 UTC."""
    return pd.Timestamp(week + timedelta(days=7)).tz_localize("UTC") + pd.Timedelta(hours=6)


class FixtureBakeryProvider:
    """Seeded and offline. Every dataset is SYNTHETIC, the stock is FICTIONAL."""

    def __init__(self, seed: int = SEED):
        self.seed = seed
        self._sales = self._build_sales()
        self._usage = self._build_usage()
        self._prices = self._build_prices()

    # -- generation --------------------------------------------------------------------
    def _build_sales(self) -> pd.DataFrame:
        rng = random.Random(f"{self.seed}:sales")
        rows = []
        for w in _weeks():
            doy = w.timetuple().tm_yday
            summer = 0.78 if 196 <= doy <= 237 else 1.0  # tourist town: August dip
            for p in PRODUCTS:
                base = _BASE_UNITS[p.name] * summer
                if p.name == "galette_des_rois":
                    base = 55 * _event_days(w, "galette_season")
                elif p.name == "buche_noel":
                    base = 28 * _event_days(w, "christmas")
                elif p.name in ("croissant", "pain_au_chocolat"):
                    base *= 1 + 0.25 * min(1, _event_days(w, "easter"))
                units = max(0.0, base * (1 + rng.gauss(0, 0.08)))
                rows.append((p.name, w, _published(w), round(units)))
        return pd.DataFrame(rows, columns=["product", "week_start", "issued_at", "units"])

    def _build_usage(self) -> pd.DataFrame:
        rng = random.Random(f"{self.seed}:usage")
        sales = self._sales.pivot(index="week_start", columns="product", values="units")
        rows = []
        for w, row in sales.iterrows():
            for ing in INGREDIENTS:
                qty = sum(row[p] * r.get(ing.name, 0.0) for p, r in _RECIPES.items())
                qty *= 1 + abs(rng.gauss(0, 0.03))  # trimming and production losses
                rows.append((ing.name, w, _published(w), round(qty, 2)))
        return pd.DataFrame(rows, columns=["ingredient", "week_start", "issued_at", "quantity"])

    def _build_prices(self) -> pd.DataFrame:
        rng = random.Random(f"{self.seed}:prices")
        rows = []
        for ing in INGREDIENTS:
            ar = 0.0
            for i, w in enumerate(_weeks()):
                ar = 0.7 * ar + rng.gauss(0, 0.015)
                drift = 1 + 0.0025 * i if ing.name in ("butter", "flour") else 1.0  # 2022 rise
                season = 1.0
                if ing.name == "butter":  # dearer before the holidays
                    season += 0.08 * math.exp(-(((w.timetuple().tm_yday - 345) / 20) ** 2))
                if ing.name == "almond_powder":
                    season += 0.06 * min(1, _event_days(w, "galette_season"))
                price = _BASE_PRICE[ing.name] * drift * season * (1 + ar)
                source = "Rungis" if "Rungis" in ing.suppliers[:1] else "Metro"
                rows.append((ing.name, w, _published(w), round(price, 3), source))
        return pd.DataFrame(
            rows, columns=["ingredient", "week_start", "issued_at", "price_eur", "source"]
        )

    # -- DataProvider -------------------------------------------------------------------
    def provenance(self) -> dict[str, str]:
        return {
            "sales": "SYNTHETIC (fixture, stands in for the Kaggle bakery data)",
            "usage": "SYNTHETIC (fixture recipes x synthetic sales)",
            "price": "SYNTHETIC (fixture, stands in for Rungis/Metro prices)",
            "stock": "FICTIONAL (initial stock is invented)",
            "finance": "SYNTHETIC",
            "staff": "SYNTHETIC",
        }

    def products(self) -> list[Product]:
        return list(PRODUCTS)

    def ingredients(self) -> list[Ingredient]:
        return list(INGREDIENTS)

    def sales_history(self) -> pd.DataFrame:
        return self._sales.copy()

    def usage_history(self) -> pd.DataFrame:
        return self._usage.copy()

    def price_history(self) -> pd.DataFrame:
        return self._prices.copy()

    def stock(self, as_of: pd.Timestamp) -> list[StockLevel]:
        """Fictional count taken at the decision instant: about 1.5 weeks of usage."""
        as_of = as_utc(as_of)
        rng = random.Random(f"{self.seed}:stock:{as_of.date()}")
        seen = self._usage.loc[self._usage["issued_at"] <= as_of]
        out = []
        for ing in INGREDIENTS:
            recent = seen.loc[seen["ingredient"] == ing.name, "quantity"].tail(4)
            weekly = float(recent.mean()) if len(recent) else 0.0
            age = rng.randint(0, max(1, ing.shelf_life_days // 3))
            out.append(StockLevel(ing.name, round(weekly * rng.uniform(0.8, 2.2), 1), as_of, age))
        return out

    def storage_capacity(self, as_of: pd.Timestamp) -> Snapshot:
        return Snapshot(as_utc(as_of), {"dry": 2500.0, "cold": 300.0, "frozen": 150.0})

    def finance(self, as_of: pd.Timestamp) -> Snapshot:
        return Snapshot(
            as_utc(as_of),
            {
                "cash_available_eur": 14000.0,
                "weekly_purchase_budget_eur": 3500.0,
                "carrying_cost_pct_per_week": 0.4,
            },
        )

    def staff(self, as_of: pd.Timestamp) -> Snapshot:
        return Snapshot(
            as_utc(as_of),
            {
                "weekly_production_hours": 140.0,  # 4 bakers x 35 h
                "absence_hours": {"2021-12-27": 35.0, "2022-08-08": 70.0},
                "extra_hourly_cost_eur": 24.0,
                "hiring_lead_time_weeks": 2,
            },
        )
