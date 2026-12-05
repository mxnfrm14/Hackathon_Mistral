"""Load Corporacion Favorita "Store Sales" (BREAD/BAKERY family + holidays) into ClickHouse.

Source: Kaggle competition "store-sales-time-series-forecasting", read from the Hugging Face
mirror ``t4tiana/store-sales-time-series-forecasting`` at a pinned commit, so no Kaggle
account is needed. Only the BREAD/BAKERY family is kept from train.csv.

Usage:
    uv run python -m ration.ingest.favorita
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ration.ingest._common import RAW_DIR, day_end_utc, day_start_utc, fetch, reload_table

HF_REPO = "t4tiana/store-sales-time-series-forecasting"
HF_REVISION = "1ac138dfdfafc520bc29831e73373954b1b7bc05"
FILES = ("train.csv", "stores.csv", "holidays_events.csv")
FAMILY = "BREAD/BAKERY"
SOURCE = "kaggle:store-sales-time-series-forecasting (hf:" + HF_REPO + ")"
SALES_TABLE = "favorita_bakery_daily"
HOLIDAYS_TABLE = "favorita_holidays"
SCHEMA_FILE = "sql/002_external_sales.sql"
LOCAL_TZ = "America/Guayaquil"

SALES_COLUMNS = [
    "sale_date",
    "store_nbr",
    "city",
    "state",
    "store_type",
    "store_cluster",
    "sales",
    "onpromotion",
    "issued_at",
    "source",
]
HOLIDAY_COLUMNS = [
    "holiday_date",
    "type",
    "locale",
    "locale_name",
    "description",
    "transferred",
    "issued_at",
    "source",
]


def download() -> Path:
    """Download the needed files into data/raw/favorita/ and return that directory."""
    folder = RAW_DIR / "favorita"
    for name in FILES:
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{name}"
        fetch(url, folder / name)
    return folder


def parse_sales(train: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    bakery = train[train["family"] == FAMILY].merge(stores, on="store_nbr", how="left")
    if bakery["city"].isna().any():
        raise ValueError("BREAD/BAKERY rows reference unknown stores")
    dates = pd.to_datetime(bakery["date"], format="%Y-%m-%d")
    df = pd.DataFrame(
        {
            "sale_date": dates.dt.date,
            "store_nbr": bakery["store_nbr"].astype("uint16"),
            "city": bakery["city"],
            "state": bakery["state"],
            "store_type": bakery["type"],
            "store_cluster": bakery["cluster"].astype("uint16"),
            "sales": bakery["sales"].astype(float),
            "onpromotion": bakery["onpromotion"].astype("uint32"),
            "issued_at": day_end_utc(dates, LOCAL_TZ),
            "source": SOURCE,
        }
    )
    return df[SALES_COLUMNS].reset_index(drop=True)


def parse_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(holidays["date"], format="%Y-%m-%d")
    df = pd.DataFrame(
        {
            "holiday_date": dates.dt.date,
            "type": holidays["type"],
            "locale": holidays["locale"],
            "locale_name": holidays["locale_name"],
            "description": holidays["description"],
            "transferred": holidays["transferred"].astype("uint8"),
            # Announcement date unknown: the holiday is only taken as known on the day itself.
            "issued_at": day_start_utc(dates, LOCAL_TZ),
            "source": SOURCE,
        }
    )
    return df[HOLIDAY_COLUMNS]


def load(folder: str | Path | None = None) -> tuple[int, int]:
    folder = Path(folder) if folder is not None else download()
    train = pd.read_csv(
        folder / "train.csv", usecols=["date", "store_nbr", "family", "sales", "onpromotion"]
    )
    sales = parse_sales(train, pd.read_csv(folder / "stores.csv"))
    holidays = parse_holidays(pd.read_csv(folder / "holidays_events.csv"))
    return (
        reload_table(SALES_TABLE, sales, SCHEMA_FILE),
        reload_table(HOLIDAYS_TABLE, holidays, SCHEMA_FILE),
    )


def main() -> None:
    n_sales, n_holidays = load()
    print(f"Loaded {n_sales} rows into {SALES_TABLE} and {n_holidays} into {HOLIDAYS_TABLE}")


if __name__ == "__main__":
    main()
