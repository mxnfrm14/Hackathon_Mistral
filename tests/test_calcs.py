from datetime import date, timedelta

import pandas as pd
import pytest

from conftest import build_fake_tables, make_fake_query
from ration.agents.calcs import (
    bake_hours_vs_roster,
    days_of_cover,
    event_uplift,
    price_episodes,
    simple_carrying_cost,
    upcoming_events,
)
from ration.agents.data import BakeryData
from ration.agents.series import Series


def _prices(values):
    weeks = pd.date_range("2026-01-05", periods=len(values), freq="7D")
    return pd.DataFrame({"week_start": weeks, "price_eur_per_kg": values})


def test_price_episode_rule():
    hit = price_episodes(_prices([10, 10, 10, 10, 11]), weeks=5)
    assert hit["latest_week_in_episode"] is True
    assert hit["n_episodes"] == 1
    assert hit["episode_weeks"] == ["2026-02-02"]
    assert (hit["threshold"], hit["trailing_weeks"]) == (0.08, 4)
    miss = price_episodes(_prices([10, 10, 10, 10, 10.8]), weeks=5)
    assert miss["latest_week_in_episode"] is False
    assert miss["n_episodes"] == 0


def test_carrying_cost():
    out = simple_carrying_cost(100, 5.0, 4)
    assert out["carrying_cost_eur"] == pytest.approx(0.08 * 100 * 5 * 4 / 52)
    assert out["annual_rate"] == 0.08


def test_days_of_cover_flags_shelf_life():
    out = days_of_cover(70, [70, 70, 70, 70], 5)
    assert out["days_of_cover"] == 7.0
    assert out["cover_exceeds_shelf_life"] is True
    assert out["excess_kg_at_risk"] == pytest.approx(20.0)


def test_days_of_cover_zero_need():
    out = days_of_cover(10, [0, 0, 0, 0], 5)
    assert out["days_of_cover"] is None
    assert "note" in out
    assert out["excess_kg_at_risk"] == 0.0


def _double_event_weeks(tables):
    """Double CROISSANT in every week overlapping January (the galette_season window)."""
    s = tables["sales_app_daily"]
    wk = s["sale_date"] - pd.to_timedelta(s["sale_date"].dt.day_of_week, unit="D")
    in_event = ((wk + pd.Timedelta(days=6)).dt.month == 1) | (wk.dt.month == 1)
    mask = (s["article"] == "CROISSANT") & in_event
    s.loc[mask, "units"] = s.loc[mask, "units"] * 2
    return tables


def test_event_uplift_on_fixture(as_of):
    tables = _double_event_weeks(build_fake_tables())
    data = BakeryData(as_of, query=make_fake_query(tables))
    out = event_uplift(data, "galette_season", ("CROISSANT",))
    assert [y["year"] for y in out["years"]] == [2025, 2026]
    assert out["mean_uplift"] == pytest.approx(2.0)
    # 2025 event weeks start Mon 2024-12-30: two real (pre-2025) days among 35
    assert out["years"][0]["simulated_share"] == pytest.approx(33 / 35)
    assert out["years"][1]["simulated_share"] == pytest.approx(1.0)
    # Easter 2026 is after as_of (2026-03-11): the window is not finished, nothing from 2026
    easter = event_uplift(data, "easter", ("CROISSANT",))
    assert 2026 not in [y["year"] for y in easter["years"]]


def test_event_uplift_unknown_event(fake_bakery_data):
    with pytest.raises(ValueError, match="galette_season"):
        event_uplift(fake_bakery_data, "nope", ("CROISSANT",))


def test_bake_hours_vs_roster_subtracts_leave():
    monday = date(2026, 7, 27)
    weeks = [monday - timedelta(weeks=k) for k in range(60, -1, -1)]
    hours = Series(
        key="bake_hours:all", kind="bake_hours", target="all", unit="hours", weeks=weeks,
        values=[100.0] * len(weeks), is_assumption_based=True,
        unmapped_unit_share=0.0, simulated_share=0.0,
    )  # fmt: skip
    out = bake_hours_vs_roster(hours, pd.Timestamp("2026-07-29 06:00", tz="UTC"))
    assert out["is_fictional_roster"] is True
    assert len(out["weeks"]) == 8
    w0, w1, w2 = out["weeks"][:3]
    assert w0["week_start"] == "2026-07-27"
    assert w0["available_hours"] == 39 + 39 + 35  # Baker C on leave
    assert w1["available_hours"] == 39 + 35  # A and C on leave
    assert w2["available_hours"] == 35 + 35  # A and B on leave
    assert w0["reference_hours_last_year"] == 100.0
    assert w0["gap_hours"] == pytest.approx(100.0 - 113.0)
    assert out["p90_needed_hours_last_52_weeks"] == 100.0


def test_upcoming_events_iso_and_offset():
    out = upcoming_events(date(2026, 12, 5), 8)
    xmas = next(e for e in out if e["event"] == "christmas")
    assert xmas["start"] == "2026-12-18"
    assert xmas["weeks_from_now"] == 1


def _scale_days(tables, article, start, end, factor):
    s = tables["sales_app_daily"]
    mask = (s["article"] == article) & (s["sale_date"] >= start) & (s["sale_date"] <= end)
    s.loc[mask, "units"] = s.loc[mask, "units"] * factor


def test_event_uplift_baseline_skips_other_events(as_of):
    tables = _double_event_weeks(build_fake_tables())
    # Christmas bump in the weeks right before January: must not enter the galette baseline.
    for y in (2024, 2025):
        _scale_days(tables, "CROISSANT", f"{y}-12-16", f"{y}-12-28", 5)
    data = BakeryData(as_of, query=make_fake_query(tables))
    out = event_uplift(data, "galette_season", ("CROISSANT",))
    assert out["mean_uplift"] == pytest.approx(2.0)


def test_event_uplift_chandeleur_baseline_skips_galette(as_of):
    tables = _double_event_weeks(build_fake_tables())
    data = BakeryData(as_of, query=make_fake_query(tables))
    out = event_uplift(data, "chandeleur", ("CROISSANT",))
    # Chandeleur (2 Feb) week has no uplift; its baseline must skip the doubled January weeks.
    y2026 = next(y for y in out["years"] if y["year"] == 2026)
    assert y2026["uplift"] == pytest.approx(1.0)


def test_event_uplift_notes_skipped_years(as_of):
    data = BakeryData(as_of, query=make_fake_query(build_fake_tables()))
    out = event_uplift(data, "easter", ("CROISSANT",))
    assert "note" in out
    assert any(k["year"] == 2026 for k in out["skipped_years"])
