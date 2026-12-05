"""Leakage-safe data access for the agents: everything is read as of one decision instant.

Rule #1: a decision at time `as_of` may only use rows with `issued_at <= as_of`. Sales carry
their own `issued_at`; price rows are published 7 days after the observation date.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable

import pandas as pd

from ration import bakery, db

QueryFn = Callable[[str, dict | None], pd.DataFrame]

PRICE_LAG = pd.Timedelta(days=7)
EGG_KG = 0.06  # one egg weighs 60 g (same assumption as ration.bakery recipes)
CLOSED_ARTICLE = "__CLOSED__"

_HEX = re.compile(r"(?:[0-9a-fA-F]{2})+")


def decode_text(value):
    """Some text columns hold the hex of latin-1 bytes: decode those, keep real text as is."""
    if isinstance(value, str) and _HEX.fullmatch(value):
        try:
            return bytes.fromhex(value).decode("latin-1")
        except ValueError:
            return value
    return value


def _num(series: pd.Series) -> pd.Series:
    """Parse numbers that may use a comma decimal; unparsable -> NaN."""
    return pd.to_numeric(
        series.astype("string").str.replace(",", ".", regex=False), errors="coerce"
    )


def _utc(series: pd.Series) -> pd.Series:
    s = pd.to_datetime(series)
    return s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")


def _month_end(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series) + pd.offsets.MonthEnd(0)


# --- Price parsers: raw table rows -> observed_on, price_eur_per_kg -------------------------
def _clean(out: pd.DataFrame) -> pd.DataFrame:
    out = out.dropna(subset=["price_eur_per_kg"])
    out = out[out["price_eur_per_kg"] > 0]
    out = out.groupby("observed_on", as_index=False)["price_eur_per_kg"].mean()
    return out.sort_values("observed_on").reset_index(drop=True)


def parse_butter(raw: pd.DataFrame) -> pd.DataFrame:
    """Rungis wholesale 'BEURRE pasteurisé' line, monthly, already in EUR/kg."""
    d = raw.copy()
    for c in ("seller", "market", "unit"):
        d[c] = d[c].map(decode_text)
    d = d[
        (d["seller"] == "Grossistes")
        & (d["market"] == "MIN de Rungis : beurre, fromage (mensuel)")
        & (d["unit"] == "BEURRE pasteurisé")
    ]
    out = pd.DataFrame(
        {"observed_on": pd.to_datetime(d["date"]), "price_eur_per_kg": _num(d["pricing"])}
    )
    return _clean(out)


def parse_eggs(raw: pd.DataFrame) -> pd.DataFrame:
    """Rungis wholesale eggs, EUR (HT) per 100 eggs -> EUR/kg at 60 g per egg."""
    d = raw.copy()
    for c in ("seller", "market", "unir"):
        d[c] = d[c].map(decode_text)
    d = d[
        (d["seller"] == "Grossistes")
        & (d["market"] == "MIN de Rungis : Suf")
        & (d["unir"] == "euro HT les 100 pièces")
    ]
    out = pd.DataFrame(
        {
            "observed_on": pd.to_datetime(d["date"]),
            "price_eur_per_kg": _num(d["pricing"]) / 100 / EGG_KG,
        }
    )
    return _clean(out)


def parse_milk(raw: pd.DataFrame) -> pd.DataFrame:
    """Retail UHT semi-skimmed milk (brick), EUR (TTC) per litre, taken as EUR/kg."""
    d = raw.copy()
    for c in ("name", "unit"):
        d[c] = d[c].map(decode_text)
    d = d[(d["name"] == "LAIT UHT demi écrémé brique") & (d["unit"] == "euro TTC le litre")]
    out = pd.DataFrame(
        {"observed_on": pd.to_datetime(d["date"]), "price_eur_per_kg": _num(d["pricing"])}
    )
    return _clean(out)


def parse_sugar(raw: pd.DataFrame) -> pd.DataFrame:
    """Monthly average EUR/ton -> EUR/kg. The table stores its header as the first row (skipped).

    A month is only known once it is over, so `observed_on` is the month end.
    """
    d = raw[raw["c1"].astype("string").str.fullmatch(r"\d{4}-\d{2}").fillna(False)]
    out = pd.DataFrame(
        {
            "observed_on": _month_end(d["c1"] + "-01"),
            "price_eur_per_kg": _num(d["c2"]) / 1000,
        }
    )
    return _clean(out)


def parse_flour(raw: pd.DataFrame) -> pd.DataFrame:
    """Monthly flour price INDEX (not EUR/kg despite the column name); observed at month end."""
    out = pd.DataFrame(
        {
            "observed_on": _month_end(raw["date"]),
            "price_eur_per_kg": _num(raw["flour_price_index"]),
        }
    )
    return _clean(out)


PRICE_SOURCES: dict[str, tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]] = {
    "butter": ("butter_pricing", parse_butter),
    "eggs": ("egg_pricing", parse_eggs),
    "milk": ("milk_pricing", parse_milk),
    "sugar": ("sugar_pricing", parse_sugar),
    "flour": ("flour_indice", parse_flour),
}


def _to_pydt(ts: pd.Timestamp):
    return ts.to_pydatetime()


class BakeryData:
    """All reads of one agent run, pinned to the decision instant `as_of`."""

    def __init__(self, as_of: pd.Timestamp, query: QueryFn = db.query_df):
        as_of = pd.Timestamp(as_of)
        if as_of.tzinfo is None or as_of.utcoffset() != pd.Timedelta(0):
            raise ValueError("as_of must be a tz-aware UTC timestamp")
        self.as_of = as_of
        self._query = query
        self._sales: pd.DataFrame | None = None
        self._prices: dict[str, pd.DataFrame] = {}
        # Agents run in parallel threads: each lazy load must happen once, not concurrently.
        self._lock = threading.RLock()

    # --- sales ------------------------------------------------------------------------------
    def _all_sales(self) -> pd.DataFrame:
        with self._lock:
            return self._load_sales()

    def _load_sales(self) -> pd.DataFrame:
        if self._sales is None:
            raw = self._query(
                "SELECT sale_date, article, units, is_open, origin, event, issued_at "
                "FROM sales_app_daily WHERE issued_at <= %(as_of)s",
                {"as_of": _to_pydt(self.as_of)},
            )
            df = raw.copy()
            df["sale_date"] = pd.to_datetime(df["sale_date"]).dt.normalize()
            df["issued_at"] = _utc(df["issued_at"])
            df = df[df["issued_at"] <= self.as_of]  # defence in depth
            self._sales = df.reset_index(drop=True)
        return self._sales

    def daily_sales(self, articles: tuple[str, ...] | None = None) -> pd.DataFrame:
        """Daily rows known at `as_of`; `articles=None` returns everything (incl. closed days)."""
        df = self._all_sales()
        if articles is not None:
            df = df[df["article"].isin(articles)]
        return df.reset_index(drop=True)

    def weekly_units(self, articles: tuple[str, ...]) -> pd.DataFrame:
        """Weekly units (Monday start) of the articles, complete weeks only.

        A week is complete when all 7 days have a known row (a closed day counts). Weeks with no
        row at all inside the history keep `units = NaN`; a closed week is a known 0.
        """
        sales = self._all_sales()
        cols = ["week_start", "units", "simulated_share"]
        if sales.empty:
            return pd.DataFrame(columns=cols)
        week = sales["sale_date"] - pd.to_timedelta(sales["sale_date"].dt.day_of_week, unit="D")
        days_known = sales.assign(week_start=week).groupby("week_start")["sale_date"].nunique()
        complete = days_known[days_known >= 7].index
        if complete.empty:
            return pd.DataFrame(columns=cols)
        sold = sales[sales["article"].isin(articles) & (sales["article"] != CLOSED_ARTICLE)]
        sold = sold.assign(
            week_start=sold["sale_date"]
            - pd.to_timedelta(sold["sale_date"].dt.day_of_week, unit="D")
        )
        sold = sold[sold["week_start"].isin(complete)]
        units = sold.groupby("week_start")["units"].sum().astype(float)
        sim = sold[sold["origin"] == "simulated"].groupby("week_start")["units"].sum()
        out = pd.DataFrame({"units": units, "sim": sim}).reindex(complete).fillna({"sim": 0.0})
        out["units"] = out["units"].fillna(0.0)  # complete week, no unit of these articles sold
        out["simulated_share"] = (out["sim"] / out["units"]).where(out["units"] > 0)
        full = pd.date_range(complete.min(), complete.max(), freq="7D")
        out = out.reindex(full)  # weeks with no row at all stay NaN
        out.index.name = "week_start"
        return out[["units", "simulated_share"]].reset_index()

    # --- prices -----------------------------------------------------------------------------
    def price_unit(self, ingredient: str) -> str:
        self._check(ingredient)
        return "index" if ingredient == "flour" else "EUR/kg"

    @staticmethod
    def _check(ingredient: str) -> None:
        if ingredient not in PRICE_SOURCES:
            raise KeyError(f"unknown ingredient {ingredient!r}; valid: {sorted(PRICE_SOURCES)}")

    def _observations(self, ingredient: str) -> pd.DataFrame:
        with self._lock:
            return self._load_observations(ingredient)

    def _load_observations(self, ingredient: str) -> pd.DataFrame:
        if ingredient not in self._prices:
            table, parser = PRICE_SOURCES[ingredient]
            raw = self._query(f"SELECT * FROM {table}", None)
            obs = parser(raw)
            obs["observed_on"] = pd.to_datetime(obs["observed_on"]).dt.tz_localize("UTC")
            # price issued_at = observation + 7 days (00:00 UTC)
            obs = obs[obs["observed_on"] + PRICE_LAG <= self.as_of]
            self._prices[ingredient] = obs.reset_index(drop=True)
        return self._prices[ingredient]

    def weekly_prices(self, ingredient: str) -> pd.DataFrame:
        """Last known price carried forward weekly, up to the last complete week."""
        self._check(ingredient)
        cols = ["week_start", "price_eur_per_kg", "observed_on"]
        obs = self._observations(ingredient)
        if obs.empty:
            return pd.DataFrame(columns=cols)
        last = (self.as_of - PRICE_LAG).tz_localize(None).normalize()
        last = last - pd.Timedelta(days=last.weekday())
        first = obs["observed_on"].min().tz_localize(None).normalize()
        first = first - pd.Timedelta(days=first.weekday())
        if first > last:
            return pd.DataFrame(columns=cols)
        weeks = pd.DataFrame(
            {"week_start": pd.date_range(first, last, freq="7D").astype("datetime64[ns]")}
        )
        weeks["week_end"] = weeks["week_start"] + pd.Timedelta(days=6)
        right = obs.assign(
            obs_naive=obs["observed_on"].dt.tz_localize(None).astype("datetime64[ns]")
        ).sort_values("obs_naive")
        merged = pd.merge_asof(
            weeks, right, left_on="week_end", right_on="obs_naive", direction="backward"
        )
        merged = merged.dropna(subset=["price_eur_per_kg"])
        merged["observed_on"] = merged["obs_naive"]
        return merged[cols].reset_index(drop=True)

    # --- stock ------------------------------------------------------------------------------
    def stock_levels(self) -> dict[str, dict]:
        """Latest stock per ingredient known at `as_of`; fictional defaults when none entered."""
        raw = self._query(
            "SELECT ingredient, kg, issued_at, is_fictional, source "
            "FROM stock_levels WHERE issued_at <= %(as_of)s",
            {"as_of": _to_pydt(self.as_of)},
        )
        out: dict[str, dict] = {}
        if len(raw):
            df = raw.copy()
            df["issued_at"] = _utc(df["issued_at"])
            df = df[df["issued_at"] <= self.as_of].sort_values("issued_at")
            for _, r in df.groupby("ingredient").tail(1).iterrows():
                out[r["ingredient"]] = {
                    "kg": float(r["kg"]),
                    "issued_at": r["issued_at"],
                    "is_fictional": bool(r["is_fictional"]),
                    "source": r["source"],
                }
        for ing in bakery.INGREDIENTS:
            if ing not in out:
                out[ing] = {
                    "kg": float(bakery.INITIAL_STOCK_KG[ing]),
                    "issued_at": self.as_of,
                    "is_fictional": True,
                    "source": "ration.bakery.INITIAL_STOCK_KG",
                }
        return out


def default_as_of(query: QueryFn = db.query_df) -> pd.Timestamp:
    """Monday after the last known sale date, 06:00 UTC."""
    last = pd.Timestamp(query("SELECT max(sale_date) AS d FROM sales_app_daily", None)["d"].iloc[0])
    last = last.normalize()
    monday = last + pd.Timedelta(days=7 - last.weekday())
    return (monday + pd.Timedelta(hours=6)).tz_localize("UTC")
