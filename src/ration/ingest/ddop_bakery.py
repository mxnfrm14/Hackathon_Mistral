"""Load the ddop "bakery" dataset (German bakery chain, daily demand) into ClickHouse.

The CSVs ship inside the ddop source distribution on PyPI. The tarball is downloaded (pinned
version and sha256) and the two files are read from it without extracting anything else.

Usage:
    uv run python -m ration.ingest.ddop_bakery
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import pandas as pd

from ration.ingest._common import RAW_DIR, day_end_utc, fetch, reload_table

VERSION = "0.7.6"
URL = (
    "https://files.pythonhosted.org/packages/71/95/"
    "5bb0e90d39f6be8bbc52cef273fc953cf1b1ce89f4c86fa9ac1f60acf725/ddop-0.7.6.tar.gz"
)
SHA256 = "def7756324fae64e64f9318b195c1daa7c4141611543a16ba744daf3993a5da2"
DATA_MEMBER = f"ddop-{VERSION}/ddop/datasets/data/bakery_data.csv"
TARGET_MEMBER = f"ddop-{VERSION}/ddop/datasets/data/bakery_target.csv"
SOURCE = f"ddop:{VERSION}:bakery"
TABLE = "chain_bakery_daily"
SCHEMA_FILE = "sql/002_external_sales.sql"
# Public holidays in the data (6 Jan, 3 Oct, 1 Nov) point to southern Germany.
LOCAL_TZ = "Europe/Berlin"

COLUMNS = [
    "sale_date",
    "store",
    "product",
    "demand",
    "is_holiday",
    "is_holiday_next2days",
    "is_schoolholiday",
    "rain_mm",
    "temperature_c",
    "promotion_currentweek",
    "promotion_lastweek",
    "issued_at",
    "source",
]


def download() -> Path:
    return fetch(URL, RAW_DIR / "ddop" / f"ddop-{VERSION}.tar.gz", sha256=SHA256)


def read_tarball(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features, target) frames read straight from the sdist."""
    with tarfile.open(path, "r:gz") as tar:
        data = pd.read_csv(tar.extractfile(DATA_MEMBER))
        target = pd.read_csv(tar.extractfile(TARGET_MEMBER))
    return data, target


def parse(data: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Join features and target into rows shaped like ``chain_bakery_daily``.

    The source ``weekday``/``month``/``year`` columns are dropped: ``weekday`` is shifted by one
    day (2016-01-02, a Saturday, is labelled FRI) and the others are derivable from the date.
    """
    if len(data) != len(target):
        raise ValueError(f"features have {len(data)} rows, target has {len(target)}")
    dates = pd.to_datetime(data["date"], format="%Y-%m-%d")
    df = pd.DataFrame(
        {
            "sale_date": dates.dt.date,
            "store": data["store"].astype("uint16"),
            "product": data["product"].astype("uint16"),
            "demand": target["demand"].astype(float).to_numpy(),
            "is_holiday": data["is_holiday"].astype("uint8"),
            "is_holiday_next2days": data["is_holiday_next2days"].astype("uint8"),
            "is_schoolholiday": data["is_schoolholiday"].astype("uint8"),
            "rain_mm": data["rain"].astype(float),
            "temperature_c": data["temperature"].astype(float),
            "promotion_currentweek": data["promotion_currentweek"].astype("uint8"),
            "promotion_lastweek": data["promotion_lastweek"].astype("uint8"),
            "issued_at": day_end_utc(dates, LOCAL_TZ),
            "source": SOURCE,
        }
    )
    if df.duplicated(["sale_date", "store", "product"]).any():
        raise ValueError("duplicate (date, store, product) rows")
    return df[COLUMNS]


def load(tarball: str | Path | None = None) -> int:
    data, target = read_tarball(tarball if tarball is not None else download())
    return reload_table(TABLE, parse(data, target), SCHEMA_FILE)


def main() -> None:
    n = load()
    print(f"Loaded {n} rows into {TABLE} (source: {SOURCE})")


if __name__ == "__main__":
    main()
