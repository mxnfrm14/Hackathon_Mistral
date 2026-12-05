"""App sales dataset (real base + analog replay + event layer). Offline, small frames."""

from __future__ import annotations

from datetime import date

import pandas as pd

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
