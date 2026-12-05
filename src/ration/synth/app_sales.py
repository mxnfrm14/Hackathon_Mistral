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

from datetime import date, timedelta

import numpy as np
import pandas as pd

from ration.events import easter_sunday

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
# date of a real year, and ordinary days never replay them.
FIXED_DATES = frozenset(
    {(12, 24), (12, 25), (12, 31), (1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11)}
)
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


def pick_analog(target: date, rng: np.random.Generator) -> date:
    """A real day standing in for ``target``.

    Fixed-date days (``FIXED_DATES``) replay the same date of a real year. Other days replay
    the real day with the same weekday nearest in the year (within 3 days, widened to 10 near
    the edges of the real span), never a fixed-date day. Ties between years are drawn by ``rng``.
    """
    years = (REAL_START.year, REAL_END.year)
    if (target.month, target.day) in FIXED_DATES:
        same = [date(y, target.month, target.day) for y in years]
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
        for holiday in (easter + timedelta(days=1), easter + timedelta(days=39),
                        easter + timedelta(days=50)):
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
        rows = rows[rows["is_open"] == 1]
        noise = rng.lognormal(0, DAY_NOISE_SIGMA) * rng.lognormal(
            0, ARTICLE_NOISE_SIGMA, len(rows)
        )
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
