"""French bakery event calendar, as weekly covariates.

Every date here is computable in advance (fixed dates, or derived from Easter), so using
future weeks is not leakage: the calendar is known at any decision instant.

Status: the event list follows the brainstorm's [Proposé] calendar. School holidays and the
August closure are NOT included (they need external data or a merchant input).
Windows are deliberate choices, logged in docs/DECISIONS.md; edit EVENT_WINDOWS to change them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import date, timedelta

import pandas as pd

DAY = timedelta(days=1)


def easter_sunday(year: int) -> date:
    """Gregorian Easter (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


def mothers_day_fr(year: int) -> date:
    """Last Sunday of May, or the first Sunday of June when it falls on Pentecost."""
    last_may = date(year, 5, 31)
    last_sunday = last_may - timedelta(days=(last_may.weekday() - 6) % 7)
    if last_sunday == easter_sunday(year) + timedelta(days=49):
        return last_sunday + timedelta(days=7)
    return last_sunday


def public_holidays_fr(year: int) -> list[date]:
    """The 11 French national public holidays (metropolitan France)."""
    easter = easter_sunday(year)
    return [
        date(year, 1, 1),
        easter + DAY,  # Easter Monday
        date(year, 5, 1),
        date(year, 5, 8),
        easter + timedelta(days=39),  # Ascension
        easter + timedelta(days=50),  # Whit Monday
        date(year, 7, 14),
        date(year, 8, 15),
        date(year, 11, 1),
        date(year, 11, 11),
        date(year, 12, 25),
    ]


# Event name -> function(year) -> (first day, last day) of the sales window, inclusive.
EVENT_WINDOWS: dict[str, Callable[[int], tuple[date, date]]] = {
    # Galettes des rois sell through all of January, peaking around Epiphany (6 Jan).
    "galette_season": lambda y: (date(y, 1, 1), date(y, 1, 31)),
    "chandeleur": lambda y: (date(y, 2, 2), date(y, 2, 2)),
    # Holy week up to Easter Sunday (chocolate, brioches).
    "easter": lambda y: (easter_sunday(y) - 6 * DAY, easter_sunday(y)),
    "mothers_day": lambda y: (mothers_day_fr(y) - 6 * DAY, mothers_day_fr(y)),
    # Bûches and festive orders: the days before Christmas, then New Year's Eve.
    "christmas": lambda y: (date(y, 12, 18), date(y, 12, 25)),
    "new_year_eve": lambda y: (date(y, 12, 26), date(y, 12, 31)),
}

EVENT_NAMES: tuple[str, ...] = (*EVENT_WINDOWS, "public_holidays")


def _overlaps(week_start: date, window: tuple[date, date]) -> bool:
    return window[0] <= week_start + 6 * DAY and week_start <= window[1]


def weekly_event_features(weeks: Iterable[date]) -> pd.DataFrame:
    """One row per week start: a 0/1 flag per event, plus the count of public holidays.

    A week is flagged when the event window overlaps its 7 days (week_start .. +6).
    """
    rows = []
    for w in weeks:
        w = pd.Timestamp(w).date()
        years = {w.year, (w + 6 * DAY).year}
        row = {"week_start": w}
        for name, window in EVENT_WINDOWS.items():
            row[name] = float(any(_overlaps(w, window(y)) for y in years))
        holidays = {h for y in years for h in public_holidays_fr(y)}
        row["public_holidays"] = float(sum(w <= h <= w + 6 * DAY for h in holidays))
        rows.append(row)
    return pd.DataFrame(rows, columns=["week_start", *EVENT_NAMES])


def events_in_horizon(as_of: date, horizon_weeks: int = 8) -> list[dict]:
    """Events whose window starts within the next `horizon_weeks` (for agent prompts)."""
    end = as_of + timedelta(weeks=horizon_weeks)
    found = []
    for year in {as_of.year, end.year}:
        for name, window in EVENT_WINDOWS.items():
            start, stop = window(year)
            if as_of <= stop and start <= end:
                found.append({"event": name, "start": start, "end": stop})
    return sorted(found, key=lambda e: e["start"])
