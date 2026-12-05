"""App sales dataset: one complete daily history for one French bakery (2021 -> yesterday).

Design: docs/superpowers/specs/2026-12-05-app-sales-dataset-design.md.

- Real days (2021-01-02 -> 2022-09-30) come from the Kaggle French bakery (``origin='real'``).
- Missing days (2022-10-01 -> 2026-12-04) replay a real day at the same place in the year
  (same weekday), with noise and price inflation (``origin='simulated'``).
- Event products (galettes, crêpes, Easter, Mother's Day, bûches, New Year's Eve) are added
  every year on the ``ration.events`` windows (``origin='simulated'``).

Everything simulated is FICTIONAL and labelled so in ``origin`` and ``source``.

Usage:
    uv run python -m ration.synth.app_sales
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ration import db
from ration.config import SEED
from ration.events import EVENT_WINDOWS, easter_sunday, mothers_day_fr
from ration.ingest._common import day_end_utc, reload_table

REAL_START = date(2021, 1, 2)
REAL_END = date(2022, 9, 30)
SIM_END = date(2026, 12, 4)

REAL_SOURCE = "kaggle:matthieugimbert/french-bakery-daily-sales"
SIM_SOURCE = "simulated:analog-replay"
EVENT_SOURCE = "simulated:event-layer"

JUNK_ARTICLES = frozenset({".", "ARTICLE 295"})
# Marker article for a closed day: one row, units 0, is_open 0.
CLOSED = "__CLOSED__"

COLUMNS = [
    "sale_date",
    "article",
    "units",
    "unit_price_eur",
    "revenue_eur",
    "is_open",
    "origin",
    "event",
    "issued_at",
    "source",
]
_BASE_COLUMNS = [c for c in COLUMNS if c not in ("issued_at", "source")]

# Days whose sales are driven by the calendar date, not the weekday: they replay the same
# date of a real year, and ordinary days never replay them. The whole of 20-31 Dec is in:
# the pre-Christmas and New Year's Eve weeks only exist in Dec 2021.
FIXED_DATES = frozenset(
    {(12, d) for d in range(20, 32)} | {(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11)}
)
# Days tied to Easter, as offsets from Easter Sunday: holy week to Easter Monday, Ascension
# (and its eve), Whit Sunday and Monday. They replay the same offset from a real Easter, and
# ordinary days never replay them.
MOVING_OFFSETS = frozenset(range(-7, 2)) | {38, 39, 49, 50}
# Assumed French bakery price inflation, applied on 1 Jan on top of the latest real price.
# 2022 is not listed: the real 2022 prices already include it.
INFLATION = {2023: 0.08, 2024: 0.03, 2025: 0.02, 2026: 0.015}
# ddop: demand the day before a public holiday is ~24% above a normal day.
HOLIDAY_EVE_UPLIFT = 1.24
DAY_NOISE_SIGMA = 0.10
ARTICLE_NOISE_SIGMA = 0.05


def _closed_rows(days: list[date], origin: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sale_date": days,
            "article": CLOSED,
            "units": 0,
            "unit_price_eur": 0.0,
            "revenue_eur": 0.0,
            "is_open": 0,
            "origin": origin,
            "event": "",
        },
        columns=_BASE_COLUMNS,
    )


def real_base(tickets: pd.DataFrame) -> pd.DataFrame:
    """Daily net units per article from ``sales_tickets`` rows, plus closed-day markers.

    ``tickets`` needs ``sale_date`` (date), ``article``, ``quantity``, ``unit_price_eur``.
    """
    t = tickets[~tickets["article"].isin(JUNK_ARTICLES)].copy()
    t["revenue_eur"] = t["quantity"] * t["unit_price_eur"].astype(float)
    g = t.groupby(["sale_date", "article"], as_index=False).agg(
        units=("quantity", "sum"), revenue_eur=("revenue_eur", "sum")
    )
    g = g[g["units"] > 0].copy()
    g["unit_price_eur"] = (g["revenue_eur"] / g["units"]).round(2)
    g["revenue_eur"] = g["revenue_eur"].round(2)
    g["is_open"] = 1
    g["origin"] = "real"
    g["event"] = ""
    open_days = set(g["sale_date"])
    last = max(tickets["sale_date"])
    closed = [d.date() for d in pd.date_range(REAL_START, last) if d.date() not in open_days]
    out = pd.concat([g[_BASE_COLUMNS], _closed_rows(closed, "real")], ignore_index=True)
    return out.sort_values(["sale_date", "article"], ignore_index=True)


def _in_real(d: date) -> bool:
    return REAL_START <= d <= REAL_END


def is_moving_holiday_day(day: date) -> bool:
    """True for days tied to Easter (see ``MOVING_OFFSETS``)."""
    return (day - easter_sunday(day.year)).days in MOVING_OFFSETS


def pick_analog(target: date, rng: np.random.Generator) -> date:
    """A real day standing in for ``target``.

    Fixed-date days (``FIXED_DATES``) replay the same date of a real year, Easter-tied days
    (``MOVING_OFFSETS``) the same offset from a real Easter. Other days replay
    the real day with the same weekday nearest in the year (within 3 days, widened to 10 near
    the edges of the real span), never a fixed-date or Easter-tied day. Ties between years are
    drawn by ``rng``.
    """
    years = (REAL_START.year, REAL_END.year)
    if (target.month, target.day) in FIXED_DATES:
        same = [date(y, target.month, target.day) for y in years]
        same = [d for d in same if _in_real(d)]
        if same:
            return same[int(rng.integers(len(same)))]
    if is_moving_holiday_day(target):
        offset = timedelta(days=(target - easter_sunday(target.year)).days)
        same = [easter_sunday(y) + offset for y in years]
        same = [d for d in same if _in_real(d)]
        if same:
            return same[int(rng.integers(len(same)))]
    doy = target.timetuple().tm_yday
    for tolerance in (3, 10):
        candidates = []
        for y in years:
            anchor = date(y, 1, 1) + timedelta(days=doy - 1)
            for offset in range(-tolerance, tolerance + 1):
                d = anchor + timedelta(days=offset)
                if (
                    d.weekday() == target.weekday()
                    and _in_real(d)
                    and (d.month, d.day) not in FIXED_DATES
                    and not is_moving_holiday_day(d)
                ):
                    candidates.append((abs(offset), d))
        if candidates:
            best = min(c[0] for c in candidates)
            nearest = sorted(d for gap, d in candidates if gap == best)
            return nearest[int(rng.integers(len(nearest)))]
    raise ValueError(f"no analog found for {target}")


def price_factor(day: date) -> float:
    """Cumulative assumed inflation from the real prices to ``day``."""
    factor = 1.0
    for year, rate in INFLATION.items():
        if year <= day.year:
            factor *= 1 + rate
    return factor


def _holiday_eves(years: range) -> set[date]:
    """Eves of the moving public holidays: Easter Monday, Ascension, Whit Monday."""
    eves = set()
    for y in years:
        easter = easter_sunday(y)
        for holiday in (
            easter + timedelta(days=1),
            easter + timedelta(days=39),
            easter + timedelta(days=50),
        ):
            eves.add(holiday - timedelta(days=1))
    return eves


def simulated_base(
    real: pd.DataFrame, start: date, end: date, rng: np.random.Generator
) -> pd.DataFrame:
    """Replay real days onto ``start..end`` (inclusive). See ``pick_analog``."""
    by_day = {d: g for d, g in real.groupby("sale_date")}
    open_real = real[real["is_open"] == 1].sort_values("sale_date")
    last_price = open_real.groupby("article")["unit_price_eur"].last()
    eves = _holiday_eves(range(start.year, end.year + 1))
    real_eves = _holiday_eves(range(REAL_START.year, REAL_END.year + 1))
    frames = []
    for ts in pd.date_range(start, end):
        target = ts.date()
        analog = pick_analog(target, rng)
        rows = by_day.get(analog)
        if rows is None or (rows["is_open"] == 0).all():
            frames.append(_closed_rows([target], "simulated"))
            continue
        # Event products are the event layer's job: replaying the real shop's few event
        # sales would block the layer on those days.
        rows = rows[(rows["is_open"] == 1) & ~rows["article"].isin(_EVENT_ARTICLES)]
        noise = rng.lognormal(0, DAY_NOISE_SIGMA) * rng.lognormal(0, ARTICLE_NOISE_SIGMA, len(rows))
        if target in eves and analog not in real_eves:
            noise = noise * HOLIDAY_EVE_UPLIFT
        units = np.rint(rows["units"].to_numpy() * noise).astype(int)
        price = (last_price.reindex(rows["article"]).to_numpy() * price_factor(target)).round(2)
        day = pd.DataFrame(
            {
                "sale_date": target,
                "article": rows["article"].to_numpy(),
                "units": units,
                "unit_price_eur": price,
                "revenue_eur": (units * price).round(2),
                "is_open": 1,
                "origin": "simulated",
                "event": "",
            }
        )
        day = day[day["units"] > 0]
        frames.append(day if len(day) else _closed_rows([target], "simulated"))
    return pd.concat(frames, ignore_index=True)[_BASE_COLUMNS]


# ---------------------------------------------------------------- event layer


@dataclass(frozen=True)
class EventProduct:
    article: str
    event: str  # a key of ration.events.EVENT_WINDOWS
    price_eur: float  # 2021-2022 price; inflated like the base after REAL_END
    peak_units: float  # expected units on the event's peak day (assumption)


# Volumes are assumptions sized for ~227 tickets/day (the real shop's average).
EVENT_PRODUCTS: list[EventProduct] = [
    EventProduct("GALETTE 8 PERS", "galette_season", 16.0, 25),
    EventProduct("GAL POIRE CHOCO 4P", "galette_season", 8.0, 8),
    EventProduct("GAL POIRE CHOCO 6P", "galette_season", 12.0, 7),
    EventProduct("CREPES X6", "chandeleur", 4.5, 30),
    EventProduct("OEUF CHOCOLAT", "easter", 9.0, 20),
    EventProduct("NID DE PAQUES", "easter", 6.0, 15),
    EventProduct("BRIOCHE DE PAQUES", "easter", 7.0, 12),
    EventProduct("FRAISIER 6P", "mothers_day", 22.0, 15),
    EventProduct("ENTREMETS 6P", "mothers_day", 24.0, 10),
    EventProduct("BUCHE 4PERS", "christmas", 14.0, 15),
    EventProduct("BUCHE 6PERS", "christmas", 21.0, 12),
    EventProduct("BUCHE 8PERS", "christmas", 28.0, 8),
    EventProduct("BRIOCHE DE NOEL", "christmas", 6.0, 10),
    EventProduct("PAIN SURPRISE", "new_year_eve", 35.0, 6),
    EventProduct("PETITS FOURS X20", "new_year_eve", 18.0, 10),
]
EVENT_NOISE_SIGMA = 0.15
_EVENT_ARTICLES = frozenset(p.article for p in EVENT_PRODUCTS)


def _galette(day: date) -> float:
    if day.month != 1:
        return 0.0
    first_weekend_days = [
        d for d in (date(day.year, 1, n) for n in range(1, 15)) if d.weekday() >= 5
    ][:4]  # the first two Saturdays and Sundays
    if day.day == 6 or day in first_weekend_days:
        return 1.0
    if day.day <= 5:
        return 0.5
    return 0.5 - 0.35 * (day.day - 7) / (31 - 7)


def _chandeleur(day: date) -> float:
    start = date(day.year, 1, 30)
    gap = (day - date(day.year, 2, 2)).days
    if not start <= day <= date(day.year, 2, 4):
        return 0.0
    return {0: 1.0, -1: 0.4, 1: 0.4}.get(gap, 0.15)


def _easter(day: date) -> float:
    gap = (easter_sunday(day.year) - day).days  # 0 = Sunday, 6 = Monday of holy week
    return {6: 0.3, 5: 0.3, 4: 0.3, 3: 0.3, 2: 0.6, 1: 1.0, 0: 0.8}.get(gap, 0.0)


def _mothers_day(day: date) -> float:
    gap = (mothers_day_fr(day.year) - day).days
    return {3: 0.2, 2: 0.4, 1: 0.8, 0: 1.0}.get(gap, 0.0)


def _christmas(day: date) -> float:
    if day.month != 12 or not 18 <= day.day <= 24:
        return 0.0
    return 1.0 if day.day == 24 else 0.1 + 0.08 * (day.day - 18)


def _new_year_eve(day: date) -> float:
    return {29: 0.2, 30: 0.5, 31: 1.0}.get(day.day, 0.0) if day.month == 12 else 0.0


_PROFILES = {
    "galette_season": _galette,
    "chandeleur": _chandeleur,
    "easter": _easter,
    "mothers_day": _mothers_day,
    "christmas": _christmas,
    "new_year_eve": _new_year_eve,
}
assert set(_PROFILES) <= set(EVENT_WINDOWS), "event names must match ration.events"


def event_profile(event: str, day: date) -> float:
    """Share of the peak volume sold on ``day`` (0 outside the event window, 1 on the peak)."""
    return _PROFILES[event](day)


def event_layer(base: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Event-product rows for the open days of ``base``, skipping (day, article) already there."""
    open_days = sorted(set(base.loc[base["is_open"] == 1, "sale_date"]))
    existing = set(zip(base["sale_date"], base["article"], strict=True))
    rows = []
    for day in open_days:
        for p in EVENT_PRODUCTS:
            share = event_profile(p.event, day)
            if share <= 0 or (day, p.article) in existing:
                continue
            units = int(np.rint(p.peak_units * share * rng.lognormal(0, EVENT_NOISE_SIGMA)))
            if units <= 0:
                continue
            price = round(p.price_eur * price_factor(day), 2)
            rows.append(
                {
                    "sale_date": day,
                    "article": p.article,
                    "units": units,
                    "unit_price_eur": price,
                    "revenue_eur": round(units * price, 2),
                    "is_open": 1,
                    "origin": "simulated",
                    "event": p.event,
                }
            )
    return pd.DataFrame(rows, columns=_BASE_COLUMNS)


# ---------------------------------------------------------------- build and load

TABLE = "sales_app_daily"
SCHEMA_FILE = "sql/003_app_sales.sql"
LOCAL_TZ = "Europe/Paris"


def build(tickets: pd.DataFrame, end: date = SIM_END, seed: int = SEED) -> pd.DataFrame:
    """Real base + replayed days up to ``end`` + event products, with issued_at and source."""
    rng = np.random.default_rng(seed)
    real = real_base(tickets)
    simulated = simulated_base(real, REAL_END + timedelta(days=1), end, rng)
    base = pd.concat([real, simulated], ignore_index=True)
    out = pd.concat([base, event_layer(base, rng)], ignore_index=True)
    out["source"] = np.select(
        [out["origin"] == "real", out["event"] != ""],
        [REAL_SOURCE, EVENT_SOURCE],
        default=SIM_SOURCE,
    )
    out["issued_at"] = day_end_utc(out["sale_date"], LOCAL_TZ).to_numpy()
    out = out.sort_values(["sale_date", "article"], ignore_index=True)
    return out[COLUMNS]


def load(end: date = SIM_END) -> int:
    """Build from ``sales_tickets`` and reload ``sales_app_daily``. Returns rows written."""
    tickets = db.query_df("SELECT sale_date, article, quantity, unit_price_eur FROM sales_tickets")
    tickets["sale_date"] = pd.to_datetime(tickets["sale_date"]).dt.date
    tickets["unit_price_eur"] = tickets["unit_price_eur"].astype(float)
    return reload_table(TABLE, build(tickets, end=end), SCHEMA_FILE)


def main() -> None:
    n = load()
    print(f"Loaded {n} rows into {TABLE} (real up to {REAL_END}, simulated up to {SIM_END})")


if __name__ == "__main__":
    main()
