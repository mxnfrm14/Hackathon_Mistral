"""Round 2 on the real bakery: `BakeryData` behind `DataProvider`, round-1 forecasts as input.

Round 1 lets the agents choose the series, calls Timestral once per series and stores the
result in ClickHouse (`forecasts`). Round 2 reads those stored forecasts: it never calls
Timestral again. Only the series round 1 forecast are available; a metric on any other
series answers "no forecast", and the guards remove a purchase that cannot be sized.

Mapping of round-1 series keys to round-2 series:
    article_units:<group or article>  -> ("sales", <same name>)      units
    ingredient_kg:<ingredient>        -> ("usage", <ingredient>)     kg
    ingredient_price:<ingredient>     -> ("price", <ingredient>)     EUR/kg (flour is an
                                         index, not a price: it is left out)
    bake_hours:all                    -> ("bake_hours", "all")       hours, read by the
                                         staff_hours_gap metric

Anti-leakage: `BakeryData` only reads rows with issued_at <= as_of, and this provider is
pinned to that one instant. A stored forecast issued after the decision instant, or whose
first week is not the decision week, is refused.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from ration import bakery, db
from ration.agents.data import BakeryData, QueryFn
from ration.agents.series import BAKE_TARGET, Series, build_series
from ration.forecast.base import as_utc

from .data import Ingredient, LeakageError, Product, Snapshot, StockLevel
from .forecasts import ForecastSeries, ForecastSet

ROUND1_KINDS = {
    "article_units": "sales",
    "ingredient_kg": "usage",
    "ingredient_price": "price",
    "bake_hours": "bake_hours",
}
_LABELS = {"flour": "Farine", "butter": "Beurre", "eggs": "Oeufs", "sugar": "Sucre", "milk": "Lait"}
_SUPPLIERS = {
    "flour": ("Metro",),
    "butter": ("Rungis",),
    "eggs": ("Rungis",),
    "sugar": ("Metro",),
    "milk": ("Metro",),
}
_PUBLISHED_AFTER = pd.Timedelta(days=7, hours=6)  # a week is known the Monday after, 06:00 UTC


def _monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


class RealBakeryProvider:
    """`DataProvider` over the ClickHouse bakery tables, pinned to one decision instant.

    `extra_articles` are single articles round 1 forecast on top of the article groups.
    """

    def __init__(
        self,
        as_of: pd.Timestamp | object,
        query: QueryFn = db.query_df,
        extra_articles: tuple[str, ...] = (),
        data: BakeryData | None = None,
    ):
        self.as_of = as_utc(as_of)
        self.data = data or BakeryData(self.as_of, query=query)
        if self.data.as_of != self.as_of:
            raise ValueError("BakeryData and the provider must share the same decision instant")
        names = list(bakery.ARTICLE_GROUPS) + [
            a for a in extra_articles if a not in bakery.ARTICLE_GROUPS
        ]
        self._product_names = list(dict.fromkeys(names))
        self._series: dict[tuple[str, str], Series] = {}

    # -- helpers -------------------------------------------------------------------------
    def series(self, kind: str, target: str) -> Series:
        """Round-1 series (leak-free, built by `BakeryData`), memoised."""
        if (kind, target) not in self._series:
            self._series[(kind, target)] = build_series(self.data, kind, target)
        return self._series[(kind, target)]

    def _pinned(self, as_of: pd.Timestamp | object) -> None:
        if as_utc(as_of) != self.as_of:
            raise ValueError(
                f"this provider is pinned to {self.as_of.isoformat()}, asked {as_of}"
            )

    def _frame(self, kind: str, targets: list[str], item_col: str, value_col: str):
        rows = []
        for target in targets:
            s = self.series(kind, target)
            for week, value in zip(s.weeks, s.values, strict=True):
                if value is None:
                    continue  # a gap stays a missing week, never a zero
                issued = min(self.as_of, pd.Timestamp(week, tz="UTC") + _PUBLISHED_AFTER)
                rows.append((target, week, issued, float(value)))
        frame = pd.DataFrame(rows, columns=[item_col, "week_start", "issued_at", value_col])
        frame["issued_at"] = pd.to_datetime(frame["issued_at"], utc=True)
        return frame

    def _minutes_per_unit(self, name: str) -> float:
        articles = bakery.resolve_articles(name)
        minutes = [bakery.BAKE_MINUTES[a] for a in articles if a in bakery.BAKE_MINUTES]
        return round(sum(minutes) / len(minutes), 2) if minutes else 0.0

    def priced_ingredients(self) -> list[str]:
        return [i for i in bakery.INGREDIENTS if self.data.price_unit(i) == "EUR/kg"]

    # -- DataProvider --------------------------------------------------------------------
    def provenance(self) -> dict[str, str]:
        # The share is measured on the visible history the forecasts were built from.
        simulated = self.series("bake_hours", BAKE_TARGET).simulated_share
        return {
            "sales": f"SIMULATED for {simulated:.0%} of the units in the visible history "
            "(sales_app_daily: real Kaggle French bakery until 2022-09-30, simulated "
            "analog-day replay and event products after)",
            "usage": "ASSUMPTION: sales x recipes from public sources (ration.bakery.RECIPES)",
            "price": "real: Rungis wholesale butter and eggs, retail milk, monthly sugar "
            "(flour is an index, not a price, and is left out)",
            "stock": "FICTIONAL unless entered by the merchant (stock_levels)",
            "finance": "FICTIONAL (ration.bakery.FINANCE)",
            "staff": "FICTIONAL (ration.bakery.STAFF_ROSTER)",
            "storage": "FICTIONAL (ration.bakery.STORAGE_CAPACITY_KG, one zone per ingredient)",
            "bake_minutes": "ASSUMPTION: unsourced estimates",
        }

    def products(self) -> list[Product]:
        return [Product(n, n, self._minutes_per_unit(n)) for n in self._product_names]

    def ingredients(self) -> list[Ingredient]:
        # One storage zone per ingredient: the fictional capacity is given per ingredient.
        return [
            Ingredient(i, _LABELS[i], "kg", bakery.SHELF_LIFE_DAYS[i], i, 1.0, _SUPPLIERS[i])
            for i in bakery.INGREDIENTS
        ]

    def sales_history(self) -> pd.DataFrame:
        return self._frame("article_units", self._product_names, "product", "units")

    def usage_history(self) -> pd.DataFrame:
        return self._frame("ingredient_kg", list(bakery.INGREDIENTS), "ingredient", "quantity")

    def price_history(self) -> pd.DataFrame:
        return self._frame(
            "ingredient_price", self.priced_ingredients(), "ingredient", "price_eur"
        )

    def stock(self, as_of: pd.Timestamp) -> list[StockLevel]:
        self._pinned(as_of)
        return [
            StockLevel(name, s["kg"], as_utc(s["issued_at"]), None, bool(s["is_fictional"]))
            for name, s in self.data.stock_levels().items()
        ]

    def storage_capacity(self, as_of: pd.Timestamp) -> Snapshot:
        self._pinned(as_of)
        return Snapshot(self.as_of, dict(bakery.STORAGE_CAPACITY_KG), "FICTIONAL")

    def finance(self, as_of: pd.Timestamp) -> Snapshot:
        self._pinned(as_of)
        return Snapshot(self.as_of, dict(bakery.FINANCE), "FICTIONAL")

    def staff(self, as_of: pd.Timestamp) -> Snapshot:
        self._pinned(as_of)
        roster = bakery.STAFF_ROSTER
        absences: dict[str, float] = {}
        for baker in roster["bakers"]:
            for week in baker["leave_weeks"]:
                absences[week] = absences.get(week, 0.0) + baker["weekly_hours"]
        return Snapshot(
            self.as_of,
            {
                "weekly_production_hours": sum(b["weekly_hours"] for b in roster["bakers"]),
                "absence_hours": absences,
                "extra_hourly_cost_eur": roster["temp_hourly_cost_eur"],
                "max_overtime_hours_per_week": roster["max_overtime_hours_per_baker_week"]
                * len(roster["bakers"]),
                "note": bakery.FICTIONAL_NOTE,
            },
            "FICTIONAL",
        )


def round1_articles(forecasts: pd.DataFrame) -> tuple[str, ...]:
    """Single articles (not groups) that round 1 forecast: they become round-2 products."""
    rows = forecasts.loc[forecasts["kind"] == "article_units", "target"]
    return tuple(dict.fromkeys(t for t in rows if t not in bakery.ARTICLE_GROUPS))


def forecast_set_from_round1(
    provider: RealBakeryProvider,
    forecasts: pd.DataFrame,
    run_id: str,
    requests: pd.DataFrame | None = None,
) -> ForecastSet:
    """Round-1 `forecasts` rows (one run) as the `ForecastSet` round 2 evaluates.

    `requests` (round-1 `forecast_requests`) only adds the series round 1 could not forecast
    to `errors`, so the agents see why a series is missing.
    """
    as_of = provider.as_of
    decision_week = _monday(as_of.date())
    out = ForecastSet(as_of=as_of, horizon_weeks=0, source=f"round1:{run_id}")
    if requests is not None:
        for _, r in requests.loc[requests["status"] != "forecast"].iterrows():
            kind = ROUND1_KINDS.get(r["kind"], r["kind"])
            out.errors[f"{kind}:{r['target']}"] = f"round 1 {r['status']}: {r['detail']}"
    if forecasts.empty:
        return out
    issued = pd.to_datetime(forecasts["issued_at"], utc=True)
    if (issued > as_of).any():
        raise LeakageError(
            f"round-1 run {run_id} holds forecasts issued at {issued.max().isoformat()}, "
            f"after the decision instant {as_of.isoformat()}"
        )
    priced = set(provider.priced_ingredients())
    for (r1_kind, target), rows in forecasts.groupby(["kind", "target"], sort=False):
        kind = ROUND1_KINDS.get(r1_kind)
        key = f"{kind or r1_kind}:{target}"
        if kind is None:
            out.errors[key] = f"unknown round-1 kind {r1_kind!r}"
            continue
        if kind == "price" and target not in priced:
            out.errors[key] = "not a EUR/kg price (index): left out of round 2"
            continue
        rows = rows.sort_values("target_week")
        weeks = [pd.Timestamp(w).date() for w in rows["target_week"]]
        if weeks[0] != decision_week:
            out.errors[key] = (
                f"round-1 forecast starts on {weeks[0]}, not on the decision week "
                f"{decision_week}: run round 1 again for this date"
            )
            continue
        series = provider.series(r1_kind, target if kind != "bake_hours" else BAKE_TARGET)
        known = [(w, v) for w, v in zip(series.weeks, series.values, strict=True) if v is not None]
        if not known:
            out.errors[key] = "no measured history visible at the decision instant"
            continue
        last = known[-1][0]
        points = [
            {
                "week": i + 1,
                "lead_weeks": (week - last).days // 7,
                "target_week": week.isoformat(),
                "p10": round(float(r.p10), 3),
                "p50": round(float(r.p50), 3),
                "p90": round(float(r.p90), 3),
            }
            for i, (week, r) in enumerate(zip(weeks, rows.itertuples(), strict=True))
        ]
        out.series[(kind, target)] = ForecastSeries(
            kind=kind,
            item=target,
            issued_at=as_of,
            model=str(rows["source"].iloc[0]),
            model_size=str(rows["model_size"].iloc[0]),
            last_actual_week=last,
            actuals=[{"week_start": w.isoformat(), "value": round(float(v), 3)} for w, v in known],
            points=points,
        )
    out.horizon_weeks = min((len(s.points) for s in out.series.values()), default=0)
    return out


def load_round1(
    run_id: str | None = None,
    not_after: pd.Timestamp | None = None,
    query: QueryFn = db.query_df,
) -> tuple[RealBakeryProvider, ForecastSet]:
    """Provider and stored forecasts of one round-1 run (default: the latest one whose
    decision instant is <= `not_after`). The decision instant is the run's own."""
    if run_id is None:
        bound = (not_after or pd.Timestamp("2100-01-01", tz="UTC")).to_pydatetime()
        found = query(
            "SELECT run_id FROM agent_runs WHERE round = 1 AND as_of <= {as_of:DateTime('UTC')} "
            "ORDER BY as_of DESC, created_at DESC LIMIT 1",
            {"as_of": bound},
        )
        if found.empty:
            raise RuntimeError("no round-1 run found: run `make round1` first")
        run_id = str(found["run_id"].iloc[0])
    runs = query(
        "SELECT as_of FROM agent_runs WHERE run_id = {run_id:String} LIMIT 1", {"run_id": run_id}
    )
    if runs.empty:
        raise RuntimeError(f"round-1 run {run_id!r} not found in agent_runs")
    as_of = pd.Timestamp(runs["as_of"].iloc[0])
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    forecasts = query(
        "SELECT * FROM forecasts WHERE run_id = {run_id:String} ORDER BY series_key, target_week",
        {"run_id": run_id},
    )
    requests = query(
        "SELECT * FROM forecast_requests WHERE run_id = {run_id:String}", {"run_id": run_id}
    )
    provider = RealBakeryProvider(as_of, query=query, extra_articles=round1_articles(forecasts))
    fset = forecast_set_from_round1(provider, forecasts, run_id, requests)
    if not fset.series:
        raise RuntimeError(f"round-1 run {run_id} has no usable forecast: {fset.errors}")
    return provider, fset
