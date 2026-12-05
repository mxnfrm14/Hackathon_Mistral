"""Parsing of the extra sales datasets (ddop, Bread Basket, Favorita). Offline, tiny frames."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from ration.ingest import bread_basket, ddop_bakery, favorita

# ---------------------------------------------------------------- ddop


def _ddop_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.DataFrame(
        {
            "date": ["2016-01-02", "2016-07-14"],
            "weekday": ["FRI", "WED"],  # shifted by one day in the source
            "month": ["JAN", "JUL"],
            "year": [2016, 2016],
            "is_schoolholiday": [1, 0],
            "is_holiday": [0, 0],
            "is_holiday_next2days": [0, 1],
            "store": [2, 7],
            "product": [101, 110],
            "rain": [11.9, 0.0],
            "temperature": [2.1, 24.5],
            "promotion_currentweek": [0, 1],
            "promotion_lastweek": [0, 0],
        }
    )
    target = pd.DataFrame({"demand": [80.0, 120.0]})
    return data, target


def test_ddop_columns_and_no_weekday():
    df = ddop_bakery.parse(*_ddop_frames())
    assert list(df.columns) == ddop_bakery.COLUMNS
    assert "weekday" not in df.columns
    assert df["demand"].tolist() == [80.0, 120.0]
    assert df["rain_mm"].iloc[0] == 11.9


def test_ddop_issued_at_is_end_of_local_day():
    df = ddop_bakery.parse(*_ddop_frames())
    # Berlin midnight ending the day: UTC+1 in winter, UTC+2 in summer.
    assert df["issued_at"].iloc[0] == datetime(2016, 1, 2, 23, 0)
    assert df["issued_at"].iloc[1] == datetime(2016, 7, 14, 22, 0)


def test_ddop_rejects_misaligned_target():
    data, target = _ddop_frames()
    with pytest.raises(ValueError, match="rows"):
        ddop_bakery.parse(data, target.iloc[:1])


# ---------------------------------------------------------------- Bread Basket


def test_bread_basket_parse(tmp_path):
    path = tmp_path / "Bakery.csv"
    path.write_text(
        "TransactionNo,Items,DateTime,Daypart,DayType\n"
        "1,Bread,2016-10-30 09:58:11,Morning,Weekend\n"
        "2,Scandinavian ,2017-01-10 15:00:00,Afternoon,Weekday\n",
        encoding="utf-8",
    )
    df = bread_basket.parse(path)
    assert list(df.columns) == bread_basket.COLUMNS
    # 2016-10-30 is the day BST ends; 09:58 is after the switch, so London = UTC.
    assert df["sold_at"].iloc[0] == datetime(2016, 10, 30, 9, 58, 11)
    assert (df["issued_at"] == df["sold_at"]).all()
    assert df["item"].iloc[1] == "Scandinavian"


# ---------------------------------------------------------------- Favorita


def test_favorita_keeps_only_bakery_and_joins_stores():
    train = pd.DataFrame(
        {
            "date": ["2013-01-02", "2013-01-02"],
            "store_nbr": [1, 1],
            "family": ["BREAD/BAKERY", "DAIRY"],
            "sales": [470.652, 900.0],
            "onpromotion": [0, 3],
        }
    )
    stores = pd.DataFrame(
        {
            "store_nbr": [1],
            "city": ["Quito"],
            "state": ["Pichincha"],
            "type": ["D"],
            "cluster": [13],
        }
    )
    df = favorita.parse_sales(train, stores)
    assert list(df.columns) == favorita.SALES_COLUMNS
    assert len(df) == 1 and df["city"].iloc[0] == "Quito"
    assert df["sales"].iloc[0] == pytest.approx(470.652)
    # Guayaquil is UTC-5 all year: midnight ending 2013-01-02 is 05:00 UTC on 2013-01-03.
    assert df["issued_at"].iloc[0] == datetime(2013, 1, 3, 5, 0)


def test_favorita_unknown_store_fails():
    train = pd.DataFrame(
        {
            "date": ["2013-01-02"],
            "store_nbr": [99],
            "family": ["BREAD/BAKERY"],
            "sales": [1.0],
            "onpromotion": [0],
        }
    )
    stores = pd.DataFrame(
        {
            "store_nbr": [1],
            "city": ["Quito"],
            "state": ["Pichincha"],
            "type": ["D"],
            "cluster": [13],
        }
    )
    with pytest.raises(ValueError, match="unknown stores"):
        favorita.parse_sales(train, stores)


def test_favorita_holiday_known_on_the_day_only():
    holidays = pd.DataFrame(
        {
            "date": ["2013-12-25"],
            "type": ["Holiday"],
            "locale": ["National"],
            "locale_name": ["Ecuador"],
            "description": ["Navidad"],
            "transferred": [False],
        }
    )
    df = favorita.parse_holidays(holidays)
    assert df["holiday_date"].iloc[0] == date(2013, 12, 25)
    assert df["issued_at"].iloc[0] == datetime(2013, 12, 25, 5, 0)
    assert df["transferred"].iloc[0] == 0
