"""Load "The Bread Basket" (Kaggle akashdeepkuila/bakery, Edinburgh) into ClickHouse.

One row per item sold. No quantity, no price: useful for basket analysis (which items sell
together, at what time of day), not for revenue.

Usage:
    uv run python -m ration.ingest.bread_basket
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ration.ingest._common import local_to_utc, reload_table

KAGGLE_HANDLE = "akashdeepkuila/bakery"
CSV_NAME = "Bakery.csv"
SOURCE = "kaggle:" + KAGGLE_HANDLE
TABLE = "basket_transactions"
SCHEMA_FILE = "sql/002_external_sales.sql"
LOCAL_TZ = "Europe/London"

COLUMNS = [
    "source_row",
    "transaction_no",
    "item",
    "sold_at",
    "issued_at",
    "daypart",
    "day_type",
    "source",
]


def download() -> Path:
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_HANDLE)) / CSV_NAME


def parse(csv_path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    sold_at = local_to_utc(pd.to_datetime(raw["DateTime"], format="%Y-%m-%d %H:%M:%S"), LOCAL_TZ)
    df = pd.DataFrame(
        {
            "source_row": pd.RangeIndex(len(raw)).astype("uint32"),
            "transaction_no": raw["TransactionNo"].astype("uint32"),
            "item": raw["Items"].str.strip(),
            "sold_at": sold_at,
            "issued_at": sold_at,
            "daypart": raw["Daypart"],
            "day_type": raw["DayType"],
            "source": SOURCE,
        }
    )
    return df[COLUMNS]


def load(csv_path: str | Path | None = None) -> int:
    return reload_table(TABLE, parse(csv_path if csv_path is not None else download()), SCHEMA_FILE)


def main() -> None:
    n = load()
    print(f"Loaded {n} rows into {TABLE} (source: {SOURCE})")


if __name__ == "__main__":
    main()
