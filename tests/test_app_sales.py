"""App sales dataset (real base + analog replay + event layer). Offline, small frames."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ration.ingest._common import day_end_utc
from ration.synth import app_sales as aps


def _tickets(rows: list[tuple[str, str, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["sale_date", "article", "quantity", "unit_price_eur"]
    ).assign(sale_date=lambda d: pd.to_datetime(d["sale_date"]).dt.date)


# ---------------------------------------------------------------- Task 1: real base


def test_real_base_aggregates_day_article():
    base = aps.real_base(
        _tickets([("2021-01-02", "BAGUETTE", 1, 0.90), ("2021-01-02", "BAGUETTE", 2, 0.90)])
    )
    row = base[base["article"] == "BAGUETTE"].iloc[0]
    assert len(base) == 1
    assert row["units"] == 3
    assert row["revenue_eur"] == 2.70
    assert row["origin"] == "real" and row["is_open"] == 1 and row["event"] == ""


def test_real_base_drops_junk_articles():
    base = aps.real_base(
        _tickets(
            [
                ("2021-01-02", "BAGUETTE", 1, 0.90),
                ("2021-01-02", ".", 1, 1.00),
                ("2021-01-02", "ARTICLE 295", 1, 1.00),
            ]
        )
    )
    assert set(base["article"]) == {"BAGUETTE"}


def test_real_base_drops_non_positive_units():
    base = aps.real_base(
        _tickets(
            [
                ("2021-01-02", "BAGUETTE", 1, 0.90),
                ("2021-01-02", "COOKIE", 1, 1.20),
                ("2021-01-02", "COOKIE", -1, 1.20),
            ]
        )
    )
    assert "COOKIE" not in set(base["article"])


def test_real_base_marks_closed_days():
    base = aps.real_base(
        _tickets([("2021-01-02", "BAGUETTE", 1, 0.90), ("2021-01-04", "BAGUETTE", 1, 0.90)])
    )
    closed = base[base["sale_date"] == date(2021, 1, 3)]
    assert len(closed) == 1
    assert closed.iloc[0]["article"] == aps.CLOSED and closed.iloc[0]["is_open"] == 0


# ---------------------------------------------------------------- Task 2: analog replay


def _doy_gap(a: date, b: date) -> int:
    g = abs(a.timetuple().tm_yday - b.timetuple().tm_yday)
    return min(g, 365 - g)


def test_analog_same_weekday():
    rng = np.random.default_rng(0)
    days = pd.date_range("2023-01-15", "2026-12-15", freq="D")
    for d in rng.choice(days, 50, replace=False):
        target = pd.Timestamp(d).date()
        if (target.month, target.day) in aps.FIXED_DATES or aps.is_moving_holiday_day(target):
            continue
        a = aps.pick_analog(target, rng)
        assert aps.REAL_START <= a <= aps.REAL_END
        assert a.weekday() == target.weekday()
        # Within 3 days, or 10 when the near candidates are fixed-date / Easter-tied days.
        assert _doy_gap(a, target) <= 10
        assert (a.month, a.day) not in aps.FIXED_DATES


def test_fixed_dates_replay_same_calendar_day():
    rng = np.random.default_rng(0)
    assert aps.pick_analog(date(2025, 12, 24), rng) == date(2021, 12, 24)
    assert aps.pick_analog(date(2023, 7, 14), rng) in (date(2021, 7, 14), date(2022, 7, 14))


def test_leap_day_has_analog():
    a = aps.pick_analog(date(2024, 2, 29), np.random.default_rng(0))
    assert a.weekday() == date(2024, 2, 29).weekday()


def _real_two_days() -> pd.DataFrame:
    # 2021-10-05 (Tue) open, 2021-10-06 (Wed) closed: analogs of Oct 2022+ Tue/Wed.
    return aps.real_base(
        _tickets(
            [
                ("2021-10-05", "BAGUETTE", 300, 0.90),
                ("2021-10-05", "CROISSANT", 80, 1.10),
                ("2021-10-07", "BAGUETTE", 280, 0.90),
            ]
        )
    )


def test_closed_analog_gives_closed_day():
    # 2025-10-08 is a Wednesday; its only real candidate is 2021-10-06, closed.
    out = aps.simulated_base(
        _real_two_days(), date(2025, 10, 8), date(2025, 10, 8), np.random.default_rng(0)
    )
    assert len(out) == 1
    assert out.iloc[0]["article"] == aps.CLOSED and out.iloc[0]["is_open"] == 0
    assert out.iloc[0]["origin"] == "simulated"


def test_simulated_open_day_scales_prices_and_units():
    # 2025-10-07 is a Tuesday -> analog 2021-10-05.
    out = aps.simulated_base(
        _real_two_days(), date(2025, 10, 7), date(2025, 10, 7), np.random.default_rng(0)
    )
    bag = out[out["article"] == "BAGUETTE"].iloc[0]
    assert 200 <= bag["units"] <= 420
    assert bag["unit_price_eur"] == round(0.90 * aps.price_factor(date(2025, 10, 7)), 2)
    assert (out["origin"] == "simulated").all() and (out["is_open"] == 1).all()


def test_price_factor():
    assert aps.price_factor(date(2022, 12, 1)) == 1.0
    assert aps.price_factor(date(2024, 6, 1)) == pytest.approx(1.08 * 1.03)
    assert aps.price_factor(date(2026, 1, 1)) == pytest.approx(1.08 * 1.03 * 1.02 * 1.015)


def test_simulated_base_reproducible():
    real = _real_two_days()
    a = aps.simulated_base(real, date(2025, 10, 1), date(2025, 10, 31), np.random.default_rng(42))
    b = aps.simulated_base(real, date(2025, 10, 1), date(2025, 10, 31), np.random.default_rng(42))
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- Task 3: event layer


def _open_base(start: date, end: date) -> pd.DataFrame:
    days = [d.date() for d in pd.date_range(start, end)]
    return pd.DataFrame(
        {
            "sale_date": days,
            "article": "BAGUETTE",
            "units": 300,
            "unit_price_eur": 0.90,
            "revenue_eur": 270.0,
            "is_open": 1,
            "origin": "real",
            "event": "",
        }
    )


def test_event_products_only_in_window():
    layer = aps.event_layer(
        _open_base(date(2023, 1, 1), date(2023, 12, 31)), np.random.default_rng(1)
    )
    assert len(layer) > 0
    for row in layer.itertuples():
        assert aps.event_profile(row.event, row.sale_date) > 0
    assert (layer["origin"] == "simulated").all()


def test_epiphany_is_galette_peak():
    assert aps.event_profile("galette_season", date(2025, 1, 6)) == 1.0
    assert aps.event_profile("galette_season", date(2025, 1, 6)) > aps.event_profile(
        "galette_season", date(2025, 1, 20)
    )
    assert aps.event_profile("chandeleur", date(2025, 2, 2)) == 1.0
    assert aps.event_profile("christmas", date(2025, 12, 24)) == 1.0
    assert aps.event_profile("christmas", date(2025, 12, 26)) == 0.0


def test_event_layer_skips_existing_rows():
    base = _open_base(date(2021, 1, 2), date(2021, 1, 31))
    real_galette = base.iloc[[7]].assign(article="GALETTE 8 PERS", units=2)  # 2021-01-09
    layer = aps.event_layer(pd.concat([base, real_galette]), np.random.default_rng(1))
    hit = layer[(layer["sale_date"] == date(2021, 1, 9)) & (layer["article"] == "GALETTE 8 PERS")]
    assert hit.empty


def test_no_event_sales_on_closed_day():
    base = _open_base(date(2025, 1, 25), date(2025, 2, 10))
    base.loc[base["sale_date"] == date(2025, 2, 2), ["article", "units", "is_open"]] = [
        aps.CLOSED,
        0,
        0,
    ]
    layer = aps.event_layer(base, np.random.default_rng(1))
    assert (layer["sale_date"] != date(2025, 2, 2)).all()


def test_every_year_has_every_event():
    layer = aps.event_layer(_open_base(aps.REAL_START, aps.SIM_END), np.random.default_rng(1))
    years = pd.to_datetime(layer["sale_date"]).dt.year
    seen = set(zip(years, layer["event"], strict=True))
    for y in range(2021, 2027):
        for event in ("galette_season", "chandeleur", "easter", "mothers_day"):
            assert (y, event) in seen, (y, event)
        if y < 2026:
            assert (y, "christmas") in seen and (y, "new_year_eve") in seen


# ---------------------------------------------------------------- Task 4: build


def _small_tickets() -> pd.DataFrame:
    rows = []
    for d in pd.date_range("2021-01-02", "2021-01-12"):
        rows += [(str(d.date()), "BAGUETTE", 300, 0.90), (str(d.date()), "CROISSANT", 80, 1.10)]
    for d in pd.date_range("2021-12-01", "2022-01-12"):
        rows += [(str(d.date()), "BAGUETTE", 320, 0.95)]
    rows += [("2022-09-30", "BAGUETTE", 310, 1.00)]
    return _tickets(rows)


def test_build_columns_and_labels():
    out = aps.build(_small_tickets(), end=date(2023, 1, 10), seed=42)
    assert list(out.columns) == aps.COLUMNS
    real = out[out["origin"] == "real"]
    assert (real["sale_date"] <= aps.REAL_END).all()
    assert (real["source"] == aps.REAL_SOURCE).all()
    sim = out[out["origin"] == "simulated"]
    assert sim["source"].str.startswith("simulated:").all()
    assert set(out["origin"]) == {"real", "simulated"}
    assert out["sale_date"].max() == date(2023, 1, 10)
    # Events exist in the real years too (galettes in Jan 2021) and after.
    galettes = out[out["article"] == "GALETTE 8 PERS"]
    assert {d.year for d in galettes["sale_date"]} >= {2021, 2022, 2023}


def test_build_issued_at_end_of_day():
    out = aps.build(_small_tickets(), end=date(2022, 12, 31), seed=42)
    expected = day_end_utc(pd.Series(out["sale_date"]), "Europe/Paris")
    assert (out["issued_at"].to_numpy() == expected.to_numpy()).all()
    assert (out["issued_at"] > pd.to_datetime(out["sale_date"])).all()


def test_build_no_duplicate_day_article():
    out = aps.build(_small_tickets(), end=date(2023, 1, 10), seed=42)
    assert not out.duplicated(["sale_date", "article"]).any()


def test_build_reproducible():
    a = aps.build(_small_tickets(), end=date(2023, 1, 10), seed=42)
    b = aps.build(_small_tickets(), end=date(2023, 1, 10), seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_replay_leaves_event_products_to_the_event_layer():
    # A real 24 Dec with 3 bûches must not cap the simulated 24 Dec at ~3 bûches.
    real = aps.real_base(
        _tickets(
            [
                ("2021-12-24", "BAGUETTE", 900, 0.95),
                ("2021-12-24", "BUCHE 4PERS", 3, 14.0),
            ]
        )
    )
    out = aps.simulated_base(real, date(2025, 12, 24), date(2025, 12, 24), np.random.default_rng(0))
    assert "BUCHE 4PERS" not in set(out["article"])
    assert "BAGUETTE" in set(out["article"])


# ---------------------------------------------------------------- final review fixes


def test_easter_relative_days_replay_easter_relative_days():
    rng = np.random.default_rng(0)
    assert aps.pick_analog(date(2025, 4, 20), rng) in (date(2021, 4, 4), date(2022, 4, 17))
    assert aps.pick_analog(date(2025, 4, 21), rng) in (date(2021, 4, 5), date(2022, 4, 18))
    assert aps.pick_analog(date(2025, 4, 19), rng) in (date(2021, 4, 3), date(2022, 4, 16))
    # Ascension 2025 = 29 May; Ascension 2021 = 13 May, 2022 = 26 May.
    assert aps.pick_analog(date(2025, 5, 29), rng) in (date(2021, 5, 13), date(2022, 5, 26))


def test_ordinary_day_never_replays_a_moving_holiday_day():
    rng = np.random.default_rng(0)
    for ts in pd.date_range("2023-03-01", "2026-06-30"):
        target = ts.date()
        if aps.is_moving_holiday_day(target) or (target.month, target.day) in aps.FIXED_DATES:
            continue
        assert not aps.is_moving_holiday_day(aps.pick_analog(target, rng)), target


def test_late_december_replays_the_same_date():
    rng = np.random.default_rng(0)
    for target in (date(2023, 12, 30), date(2024, 12, 27), date(2022, 12, 23), date(2025, 12, 26)):
        assert aps.pick_analog(target, rng) == date(2021, target.month, target.day)
