"""Parsing of the Kaggle bakery sales CSV. Offline: uses a small CSV in the same format."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from ration.ingest import bakery_sales

RAW = """\
,date,time,ticket_number,article,Quantity,unit_price
0,2021-01-02,08:38,150040.0,BAGUETTE,1.0,"0,90 €"
1,2021-01-02,08:38,150040.0,PAIN AU CHOCOLAT,3.0,"1,20 €"
898,2021-01-03,10:41,150265.0,BAGUETTE,-1.0,"0,90 €"
5000,2021-07-14,12:00,170000.0,GALETTE 8 PERS ,1.0,"24,00 €"
"""


@pytest.fixture
def parsed(tmp_path) -> pd.DataFrame:
    path = tmp_path / "Bakery sales.csv"
    path.write_text(RAW, encoding="utf-8")
    return bakery_sales.parse(path)


def test_columns_match_table(parsed):
    assert list(parsed.columns) == bakery_sales.COLUMNS
    assert len(parsed) == 4


def test_local_paris_time_is_stored_in_utc(parsed):
    # Winter: Paris = UTC+1. Summer: Paris = UTC+2.
    assert parsed["sold_at"].iloc[0] == datetime(2021, 1, 2, 7, 38)
    assert parsed["sold_at"].iloc[3] == datetime(2021, 7, 14, 10, 0)
    assert parsed["sale_date"].iloc[3] == date(2021, 7, 14)


def test_issued_at_is_never_after_the_sale(parsed):
    # Anti-leakage: a sale is known when it happens, not before and not later.
    assert (parsed["issued_at"] == parsed["sold_at"]).all()


def test_price_quantity_and_refunds(parsed):
    assert parsed["unit_price_eur"].tolist() == [0.90, 1.20, 0.90, 24.00]
    assert parsed["quantity"].tolist() == [1, 3, -1, 1]  # refunds kept
    assert parsed["ticket_number"].iloc[0] == 150040
    assert parsed["source_row"].tolist() == [0, 1, 898, 5000]


def test_article_trimmed_and_source_labelled(parsed):
    assert parsed["article"].iloc[3] == "GALETTE 8 PERS"
    assert (parsed["source"] == "kaggle:matthieugimbert/french-bakery-daily-sales").all()


def test_bad_price_fails_loudly(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(RAW.replace('"0,90 €"', '"0.90 EUR"', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="unit_price"):
        bakery_sales.parse(path)
