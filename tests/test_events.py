"""Event calendar: dates checked against published calendars."""

from datetime import date

import pytest

from ration.events import (
    EVENT_NAMES,
    easter_sunday,
    events_in_horizon,
    mothers_day_fr,
    public_holidays_fr,
    weekly_event_features,
)


@pytest.mark.parametrize(
    ("year", "expected"),
    [(2021, date(2021, 4, 4)), (2022, date(2022, 4, 17)), (2024, date(2024, 3, 31)),
     (2025, date(2025, 4, 20)), (2026, date(2026, 4, 5))],
)  # fmt: skip
def test_easter(year, expected):
    assert easter_sunday(year) == expected


def test_mothers_day_moves_to_june_when_it_falls_on_pentecost():
    assert mothers_day_fr(2022) == date(2022, 5, 29)
    assert mothers_day_fr(2004) == date(2004, 6, 6)  # 30 May 2004 was Pentecost


def test_public_holidays_count_and_ascension():
    holidays = public_holidays_fr(2025)
    assert len(holidays) == 11
    assert date(2025, 5, 29) in holidays  # Ascension 2025


def test_weekly_flags():
    weeks = [date(2025, 1, 6), date(2025, 3, 3), date(2025, 4, 14), date(2025, 12, 22),
             date(2025, 12, 29)]  # fmt: skip
    f = weekly_event_features(weeks).set_index("week_start")
    assert list(f.columns) == list(EVENT_NAMES)
    assert f.loc[date(2025, 1, 6), "galette_season"] == 1
    assert f.loc[date(2025, 3, 3)].sum() == 0  # an ordinary week
    assert f.loc[date(2025, 4, 14), "easter"] == 1  # week ending on Easter Sunday 20 Apr
    assert f.loc[date(2025, 12, 22), "christmas"] == 1
    assert f.loc[date(2025, 12, 22), "public_holidays"] == 1  # 25 Dec
    # Week of 29 Dec 2025 crosses the year: New Year's Eve, galette season and 1 Jan 2026.
    assert f.loc[date(2025, 12, 29), "new_year_eve"] == 1
    assert f.loc[date(2025, 12, 29), "galette_season"] == 1
    assert f.loc[date(2025, 12, 29), "public_holidays"] == 1


def test_events_in_horizon_crosses_year():
    names = [e["event"] for e in events_in_horizon(date(2025, 12, 1), 8)]
    assert names[:3] == ["christmas", "new_year_eve", "galette_season"]
    assert "chandeleur" not in names  # 2 Feb is beyond 8 weeks from 1 Dec
