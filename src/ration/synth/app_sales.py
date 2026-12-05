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

from datetime import date

import pandas as pd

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
