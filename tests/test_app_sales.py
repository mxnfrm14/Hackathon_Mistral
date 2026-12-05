"""App sales dataset (real base + analog replay + event layer). Offline, small frames."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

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
        if (target.month, target.day) in aps.FIXED_DATES:
            continue
        a = aps.pick_analog(target, rng)
        assert aps.REAL_START <= a <= aps.REAL_END
        assert a.weekday() == target.weekday()
        assert _doy_gap(a, target) <= 3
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
