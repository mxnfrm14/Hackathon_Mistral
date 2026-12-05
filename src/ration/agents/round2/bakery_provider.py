"""Real-data provider for the agent round: ClickHouse through `BakeryData`.

Replaces the SYNTHETIC `FixtureBakeryProvider`. What is real, assumed or fictional is spelled
out in `provenance()` and shown everywhere downstream:

- sales   : `sales_app_daily` (real Kaggle French Bakery to 2022-09-30, SIMULATED replay after)
- usage   : sales x generic public recipes (`ration.bakery`), an ASSUMPTION
- prices  : Rungis wholesale butter and eggs, retail milk, monthly sugar average. Flour only has
            a price index that stopped in 2025-01, so there is no flour price series.
- stock   : `stock_levels` when entered by hand, else the FICTIONAL initial stock
- storage, finance, staff: FICTIONAL

Anti-leakage: the provider is pinned to one instant (`BakeryData(as_of)` already drops every
row published later), and each weekly row carries the `issued_at` at which it became known, so
`VisibleData` filters a second time.
"""

from __future__ import annotations

import pandas as pd

from ration import bakery, db
from ration.agents.data import CLOSED_ARTICLE, PRICE_LAG, BakeryData, QueryFn, default_as_of
from ration.agents.series import build_series
from ration.forecast.base import as_utc
from ration.forecast.savings import ANNUAL_CARRYING_RATE

from .data import Ingredient, Product, Snapshot, StockLevel

HISTORY_WEEKS = 156
RECENT_WEEKS = 52  # window used to weight bake minutes and to report the simulated share
MAX_PRICE_AGE_WEEKS = 13  # same staleness rule as round 1
OTHER = "other"
STOCK_SQL = "sql/004_forecast_round.sql"  # creates stock_levels

PRODUCT_LABELS = {
    "baguettes": "Baguettes",
    "viennoiseries": "Viennoiseries",
    "galettes": "Galettes des rois",
    "buches": "Bûches and Christmas brioche",
    "crepes": "Crêpes",
    "easter": "Easter products",
    OTHER: "Other breads, pastries and snacks",
}
INGREDIENT_LABELS = {
    "flour": "Flour",
    "butter": "Butter",
    "eggs": "Eggs (kg, 60 g each)",
    "sugar": "Sugar",
    "milk": "Milk (1 l = 1 kg)",
}
ZONES = {"flour": "dry", "sugar": "dry", "butter": "cold", "eggs": "cold", "milk": "cold"}
PRICE_SOURCE = {
    "butter": "Rungis wholesale (monthly)",
    "eggs": "Rungis wholesale",
    "milk": "retail UHT milk, incl. VAT",
    "sugar": "monthly average, EUR/ton",
}
SUPPLIERS = {"butter": ("Rungis",), "eggs": ("Rungis",)}

# FICTIONAL: no finance data exists for this bakery. The carrying rate is the one declared in
# docs/METHODOLOGY.md (8 % a year), expressed per week.
FINANCE = {
    "cash_available_eur": 12000.0,
    "weekly_purchase_budget_eur": 2500.0,
    "carrying_cost_pct_per_week": round(100 * ANNUAL_CARRYING_RATE / 52, 3),
}
HIRING_LEAD_TIME_WEEKS = 2  # FICTIONAL


def product_articles() -> dict[str, tuple[str, ...]]:
    """Product name -> articles. Every article with a recipe belongs to exactly one product."""
    groups = dict(bakery.ARTICLE_GROUPS)
    grouped = {a for arts in groups.values() for a in arts}
    groups[OTHER] = tuple(a for a in bakery.RECIPES if a not in grouped)
    return groups


def _known_on(week_start: pd.Series) -> pd.Series:
    """A week is known once its Sunday is over: the next Monday, 00:00 UTC."""
    return (pd.to_datetime(week_start) + pd.Timedelta(days=7)).dt.tz_localize("UTC")


class BakeryProvider:
    """`DataProvider` on the live tables, as known at `as_of` (default: next Monday 06:00 UTC)."""

    def __init__(
        self,
        as_of: pd.Timestamp | object | None = None,
        query: QueryFn = db.query_df,
        history_weeks: int = HISTORY_WEEKS,
    ):
        if query is db.query_df:
            db.run_sql_file(STOCK_SQL)  # idempotent; BakeryData reads stock_levels
        self.as_of = as_utc(as_of) if as_of is not None else default_as_of(query)
        self.history_weeks = history_weeks
        self._query = query
        self._data = BakeryData(self.as_of, query=query)
        self._frames: dict[str, pd.DataFrame] = {}

    # -- helpers ------------------------------------------------------------------------
    def _recent_units(self) -> pd.Series:
        """Units per article over the last visible year (already limited to `as_of`)."""
        sales = self._data.daily_sales()
        sales = sales[sales["article"] != CLOSED_ARTICLE]
        if sales.empty:
            return pd.Series(dtype=float)
        since = sales["sale_date"].max() - pd.Timedelta(weeks=RECENT_WEEKS)
        return sales[sales["sale_date"] > since].groupby("article")["units"].sum().astype(float)

    def _minutes_per_unit(self, articles: tuple[str, ...], units: pd.Series) -> float:
        """Bake minutes per unit sold, weighted by what the group actually sold recently."""
        weights = {a: float(units.get(a, 0.0)) for a in articles}
        total = sum(weights.values())
        if total <= 0:
            return round(sum(bakery.BAKE_MINUTES[a] for a in articles) / len(articles), 2)
        return round(sum(bakery.BAKE_MINUTES[a] * w for a, w in weights.items()) / total, 2)

    def _last_sales_week(self) -> pd.Timestamp | None:
        sales = self.sales_history()
        return None if sales.empty else pd.Timestamp(sales["week_start"].max())

    # -- metadata -----------------------------------------------------------------------
    def provenance(self) -> dict[str, str]:
        sales = self._data.daily_sales()
        sales = sales[sales["article"] != CLOSED_ARTICLE]
        if sales.empty:
            sales_note = "EMPTY: no sales known at the decision instant"
        else:
            recent = sales[
                sales["sale_date"] > sales["sale_date"].max() - pd.Timedelta(weeks=RECENT_WEEKS)
            ]
            total = float(recent["units"].sum())
            sim = float(recent.loc[recent["origin"] == "simulated", "units"].sum())
            share = sim / total if total else 0.0
            if share == 0:
                sales_note = "real: Kaggle French Bakery sales (ClickHouse sales_app_daily)"
            else:
                sales_note = (
                    f"SIMULATED for {share:.0%} of the units of the last {RECENT_WEEKS} visible "
                    "weeks: real Kaggle French Bakery sales to 2022-09-30, replayed after "
                    "(ClickHouse sales_app_daily)"
                )
        stock = self.stock(self.as_of)
        fictional = [s.ingredient for s in stock if s.is_fictional]
        if not fictional:
            stock_note = "real: entered by hand (ClickHouse stock_levels)"
        elif len(fictional) == len(stock):
            stock_note = "FICTIONAL (initial stock is invented, nothing entered yet)"
        else:
            stock_note = f"PARTLY FICTIONAL: entered by hand except {fictional}"
        return {
            "sales": sales_note,
            "usage": "ASSUMPTION: generic public recipes (ration.bakery) x sales",
            "price": (
                "real: Rungis wholesale butter and eggs, retail UHT milk, monthly sugar average "
                "(ClickHouse); no flour price in EUR/kg"
            ),
            "stock": stock_note,
            "storage": "FICTIONAL (ration.bakery.STORAGE_CAPACITY_KG)",
            "finance": "FICTIONAL (cash and budget are invented)",
            "staff": "FICTIONAL (ration.bakery.STAFF_ROSTER)",
        }

    def products(self) -> list[Product]:
        units = self._recent_units()
        return [
            Product(name, PRODUCT_LABELS.get(name, name), self._minutes_per_unit(articles, units))
            for name, articles in product_articles().items()
        ]

    def ingredients(self) -> list[Ingredient]:
        return [
            Ingredient(
                name,
                INGREDIENT_LABELS[name],
                "kg",
                bakery.SHELF_LIFE_DAYS[name],
                ZONES[name],
                1.0,
                SUPPLIERS.get(name, ()),
            )
            for name in bakery.INGREDIENTS
        ]

    # -- weekly history -----------------------------------------------------------------
    def sales_history(self) -> pd.DataFrame:
        if "sales" not in self._frames:
            parts = []
            for name, articles in product_articles().items():
                w = self._data.weekly_units(articles).tail(self.history_weeks)
                w = w.dropna(subset=["units"])
                parts.append(
                    pd.DataFrame(
                        {
                            "product": name,
                            "week_start": w["week_start"].to_numpy(),
                            "issued_at": _known_on(w["week_start"]).to_numpy(),
                            "units": w["units"].to_numpy(dtype=float),
                        }
                    )
                )
            frame = pd.concat(parts, ignore_index=True)
            frame["issued_at"] = pd.to_datetime(frame["issued_at"], utc=True)
            self._frames["sales"] = frame
        return self._frames["sales"].copy()

    def usage_history(self) -> pd.DataFrame:
        if "usage" not in self._frames:
            rows = []
            for name in bakery.INGREDIENTS:
                s = build_series(self._data, "ingredient_kg", name, self.history_weeks)
                rows += [
                    (name, pd.Timestamp(w), round(v, 3))
                    for w, v in zip(s.weeks, s.values, strict=True)
                    if v is not None
                ]
            frame = pd.DataFrame(rows, columns=["ingredient", "week_start", "quantity"])
            frame.insert(2, "issued_at", _known_on(frame["week_start"]))
            self._frames["usage"] = frame
        return self._frames["usage"].copy()

    def price_history(self) -> pd.DataFrame:
        """Weekly EUR/kg, last known price carried forward. A week's row is known once the week
        is over AND the quote behind it is published (observation + 7 days)."""
        if "price" not in self._frames:
            last_week = self._last_sales_week()
            parts = []
            for name in bakery.INGREDIENTS:
                if self._data.price_unit(name) != "EUR/kg":
                    continue  # flour: an index, not a price
                p = self._data.weekly_prices(name)
                if p.empty:
                    continue
                age = self.as_of.tz_localize(None) - p["observed_on"].max()
                if age > pd.Timedelta(weeks=MAX_PRICE_AGE_WEEKS):
                    continue  # stale quote: carrying it further is not data
                if last_week is not None:
                    p = p[p["week_start"] <= last_week]  # same last week as sales and usage
                p = p.tail(self.history_weeks)
                published = (pd.to_datetime(p["observed_on"]) + PRICE_LAG).dt.tz_localize("UTC")
                issued = pd.concat([published, _known_on(p["week_start"])], axis=1).max(axis=1)
                parts.append(
                    pd.DataFrame(
                        {
                            "ingredient": name,
                            "week_start": p["week_start"].to_numpy(),
                            "issued_at": issued.to_numpy(),
                            "price_eur": p["price_eur_per_kg"].round(4).to_numpy(dtype=float),
                            "source": PRICE_SOURCE.get(name, ""),
                        }
                    )
                )
            cols = ["ingredient", "week_start", "issued_at", "price_eur", "source"]
            frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
            frame["issued_at"] = pd.to_datetime(frame["issued_at"], utc=True)
            self._frames["price"] = frame
        return self._frames["price"].copy()

    # -- snapshots ----------------------------------------------------------------------
    def stock(self, as_of: pd.Timestamp) -> list[StockLevel]:
        as_of = as_utc(as_of)
        levels = BakeryData(as_of, query=self._query).stock_levels()
        return [
            StockLevel(
                ingredient=name,
                quantity=float(levels[name]["kg"]),
                issued_at=as_utc(levels[name]["issued_at"]),
                oldest_lot_age_days=None,
                is_fictional=bool(levels[name]["is_fictional"]),
            )
            for name in bakery.INGREDIENTS
        ]

    def storage_capacity(self, as_of: pd.Timestamp) -> Snapshot:
        zones: dict[str, float] = {}
        for name, kg in bakery.STORAGE_CAPACITY_KG.items():
            zones[ZONES[name]] = zones.get(ZONES[name], 0.0) + kg
        return Snapshot(as_utc(as_of), zones, "FICTIONAL")

    def finance(self, as_of: pd.Timestamp) -> Snapshot:
        return Snapshot(as_utc(as_of), dict(FINANCE), "FICTIONAL")

    def staff(self, as_of: pd.Timestamp) -> Snapshot:
        roster = bakery.STAFF_ROSTER
        absences: dict[str, float] = {}
        for baker in roster["bakers"]:
            for week in baker["leave_weeks"]:
                absences[week] = absences.get(week, 0.0) + baker["weekly_hours"]
        return Snapshot(
            as_utc(as_of),
            {
                "weekly_production_hours": sum(b["weekly_hours"] for b in roster["bakers"]),
                "absence_hours": absences,
                "extra_hourly_cost_eur": roster["temp_hourly_cost_eur"],
                "hiring_lead_time_weeks": HIRING_LEAD_TIME_WEEKS,
                "max_overtime_hours_per_week": roster["max_overtime_hours_per_baker_week"]
                * len(roster["bakers"]),
            },
            "FICTIONAL",
        )
