"""Load the real bakery sales dataset (Kaggle) into ClickHouse.

Dataset: "French Bakery Daily Sales" by Matthieu Gimbert,
``matthieugimbert/french-bakery-daily-sales``, file ``Bakery sales.csv``: one row per ticket
line, 2021-01-02 -> 2022-09-30. Public download, no Kaggle credentials needed.

Usage:
    uv run python -m ration.ingest.bakery_sales            # download, parse, reload table
    uv run python -m ration.ingest.bakery_sales --csv PATH # use a local copy instead

The load is a full reload: the table is truncated, then every row is inserted again.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ration import db

KAGGLE_HANDLE = "matthieugimbert/french-bakery-daily-sales"
CSV_NAME = "Bakery sales.csv"
SOURCE = "kaggle:" + KAGGLE_HANDLE
TABLE = "sales_tickets"
SCHEMA_FILE = "sql/001_sales.sql"
# The dataset gives no timezone. It is a French bakery, so times are read as Paris time.
LOCAL_TZ = "Europe/Paris"

COLUMNS = [
    "source_row",
    "sale_date",
    "sold_at",
    "issued_at",
    "ticket_number",
    "article",
    "quantity",
    "unit_price_eur",
    "source",
]


def download() -> Path:
    """Download the dataset (cached by kagglehub) and return the CSV path."""
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_HANDLE)) / CSV_NAME


def _parse_price(series: pd.Series) -> pd.Series:
    """'1,20 €' -> 1.20. Fails loudly on any value that does not match the format."""
    cleaned = series.str.replace(" ", " ").str.strip()
    bad = ~cleaned.str.fullmatch(r"\d+,\d{2} €")
    if bad.any():
        raise ValueError(f"unexpected unit_price values: {cleaned[bad].unique()[:5].tolist()}")
    return cleaned.str.removesuffix(" €").str.replace(",", ".").astype(float)


def parse(csv_path: str | Path) -> pd.DataFrame:
    """Read the raw CSV and return rows shaped like the ``sales_tickets`` table."""
    raw = pd.read_csv(csv_path)
    local = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y-%m-%d %H:%M")
    # Naive UTC: clickhouse-connect writes naive datetimes as-is into DateTime('UTC').
    sold_at = (
        local.dt.tz_localize(LOCAL_TZ, ambiguous="raise", nonexistent="raise")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )
    if (raw["ticket_number"] % 1 != 0).any() or (raw["Quantity"] % 1 != 0).any():
        raise ValueError("ticket_number and Quantity must be whole numbers")

    df = pd.DataFrame(
        {
            "source_row": raw["Unnamed: 0"].astype("uint32"),
            "sale_date": pd.to_datetime(raw["date"], format="%Y-%m-%d").dt.date,
            "sold_at": sold_at,
            "issued_at": sold_at,  # a ticket line is known when it is rung up
            "ticket_number": raw["ticket_number"].astype("uint64"),
            "article": raw["article"].str.strip(),
            "quantity": raw["Quantity"].astype("int32"),
            "unit_price_eur": _parse_price(raw["unit_price"]),
            "source": SOURCE,
        }
    )
    return df[COLUMNS]


def load(csv_path: str | Path | None = None) -> int:
    """Create the schema, truncate ``sales_tickets`` and insert the dataset. Returns row count."""
    df = parse(csv_path if csv_path is not None else download())
    db.run_sql_file(SCHEMA_FILE)
    db.command(f"TRUNCATE TABLE {TABLE}")
    written = db.insert_df(TABLE, df)
    stored = db.command(f"SELECT count() FROM {TABLE}")
    if int(stored) != len(df):
        raise RuntimeError(f"{TABLE} holds {stored} rows, expected {len(df)}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, help="local CSV instead of downloading from Kaggle")
    args = parser.parse_args()
    n = load(args.csv)
    print(f"Loaded {n} rows into {TABLE} (source: {SOURCE})")


if __name__ == "__main__":
    main()
