"""Catalogue of forecastable weekly series and a deterministic, leakage-free builder.

Agents ask for `kind:target` series; everything is built from `BakeryData`, which only exposes
rows with `issued_at <= as_of`. Gaps stay `None` (never zero); only closed weeks are known zeros.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from ration import bakery
from ration.agents.data import CLOSED_ARTICLE, BakeryData

KINDS = ("article_units", "ingredient_kg", "ingredient_price", "bake_hours")
BAKE_TARGET = "all"
UNITS = {"article_units": "units", "ingredient_kg": "kg", "bake_hours": "hours"}


@dataclass(frozen=True)
class Series:
    key: str
    kind: str
    target: str
    unit: str
    weeks: list[date]
    values: list[float | None]
    is_assumption_based: bool
    unmapped_unit_share: float
    simulated_share: float

    @property
    def last_known_week(self) -> date | None:
        known = [w for w, v in zip(self.weeks, self.values, strict=True) if v is not None]
        return known[-1] if known else None


def series_key(kind: str, target: str) -> str:
    return f"{kind}:{target}"


def _valid_targets(kind: str) -> list[str]:
    if kind == "article_units":
        return sorted(set(bakery.ARTICLE_GROUPS) | set(bakery.RECIPES))
    if kind in ("ingredient_kg", "ingredient_price"):
        return list(bakery.INGREDIENTS)
    return [BAKE_TARGET]


def validate_request(kind: str, target: str) -> None:
    """Raise ValueError naming the valid choices when the request is not buildable."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; valid kinds: {list(KINDS)}")
    targets = _valid_targets(kind)
    if target not in targets:
        shown = (
            f"article groups {sorted(bakery.ARTICLE_GROUPS)} or one of the mapped articles "
            f"{sorted(bakery.RECIPES)}"
            if kind == "article_units"
            else str(targets)
        )
        raise ValueError(f"unknown target {target!r} for kind {kind!r}; valid targets: {shown}")


def _clean(values: pd.Series) -> list[float | None]:
    return [None if pd.isna(v) else float(v) for v in values]


def _weeks(frame: pd.DataFrame) -> list[date]:
    return [pd.Timestamp(w).date() for w in frame["week_start"]]


def _sold_articles(data: BakeryData) -> list[str]:
    sales = data.daily_sales()
    return sorted(set(sales["article"]) - {CLOSED_ARTICLE})


def _simulated_share(frame: pd.DataFrame) -> float:
    f = frame.dropna(subset=["units"])
    total = f["units"].sum()
    if total <= 0:
        return 0.0
    return float((f["units"] * f["simulated_share"].fillna(0.0)).sum() / total)


def _weighted_sum(
    data: BakeryData, weights: dict[str, float], history_weeks: int, kind: str, target: str
) -> Series:
    """Σ weekly units × weight over ALL sold articles; unmapped ones contribute nothing."""
    articles = _sold_articles(data)
    allw = data.weekly_units(tuple(articles)).tail(history_weeks).reset_index(drop=True)
    mapped = [a for a in articles if weights.get(a)]
    unmapped = [a for a in articles if a not in bakery.RECIPES]
    if allw.empty:
        return Series(series_key(kind, target), kind, target, UNITS[kind], [], [], True, 0.0, 0.0)
    cols = {}
    for a in mapped:
        w = data.weekly_units((a,)).set_index("week_start")["units"]
        cols[a] = w.reindex(allw["week_start"]) * weights[a]
    total = (
        pd.DataFrame(cols, index=allw["week_start"])
        if cols
        else pd.DataFrame(index=allw["week_start"])
    )
    values = total.sum(axis=1, min_count=1) if cols else pd.Series(float("nan"), index=total.index)
    values = values.where(allw["units"].notna().to_numpy())
    all_units = float(allw["units"].sum())
    unmapped_units = 0.0
    if unmapped:
        u = data.weekly_units(tuple(unmapped)).set_index("week_start")["units"]
        unmapped_units = float(u.reindex(allw["week_start"]).sum())
    share = unmapped_units / all_units if all_units > 0 else 0.0
    return Series(
        series_key(kind, target),
        kind,
        target,
        UNITS[kind],
        _weeks(allw),
        _clean(values),
        True,
        share,
        _simulated_share(allw),
    )


def build_series(data: BakeryData, kind: str, target: str, history_weeks: int = 156) -> Series:
    validate_request(kind, target)
    key = series_key(kind, target)
    if kind == "article_units":
        w = data.weekly_units(bakery.resolve_articles(target)).tail(history_weeks)
        return Series(
            key,
            kind,
            target,
            "units",
            _weeks(w),
            _clean(w["units"]),
            False,
            0.0,
            _simulated_share(w),
        )
    if kind == "ingredient_price":
        p = data.weekly_prices(target)
        if not p.empty:
            # Drop the carried-forward tail after the last observation: it is not new data.
            p = p[p["week_start"] <= p["observed_on"].max()]
        p = p.tail(history_weeks)
        return Series(
            key,
            kind,
            target,
            data.price_unit(target),
            _weeks(p),
            _clean(p["price_eur_per_kg"]),
            False,
            0.0,
            0.0,
        )
    if kind == "ingredient_kg":
        weights = {a: r[target] / 1000 for a, r in bakery.RECIPES.items()}
    else:
        weights = {a: m / 60 for a, m in bakery.BAKE_MINUTES.items()}
    return _weighted_sum(data, weights, history_weeks, kind, target)


def is_stale(series: Series, as_of: pd.Timestamp, max_age_weeks: int = 13) -> bool:
    last = series.last_known_week
    if last is None:
        return True
    return (as_of.date() - last).days > max_age_weeks * 7


def catalog(data: BakeryData) -> list[dict]:
    """What can be requested: one entry per kind (ingredient kinds carry last known weeks)."""
    out = []
    for kind in KINDS:
        entry: dict = {
            "kind": kind,
            "targets": _valid_targets(kind),
            "unit": UNITS.get(kind, "EUR/kg"),
        }
        if kind == "article_units":
            entry["targets"] = list(bakery.ARTICLE_GROUPS) + sorted(bakery.RECIPES)
        if kind == "ingredient_price":
            entry["unit_by_target"] = {i: data.price_unit(i) for i in bakery.INGREDIENTS}
        if kind in ("ingredient_kg", "ingredient_price"):
            entry["last_known_week"] = {
                i: (lk.isoformat() if (lk := build_series(data, kind, i).last_known_week) else None)
                for i in bakery.INGREDIENTS
            }
        out.append(entry)
    return out
