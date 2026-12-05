"""Helpers shared by the dataset loaders: downloads, timezones, reload into ClickHouse."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pandas as pd

from ration import db
from ration.config import PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data" / "raw"


def fetch(url: str, dest: Path, sha256: str | None = None) -> Path:
    """Download ``url`` to ``dest`` once (reused if present). Checks ``sha256`` when given."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        tmp.replace(dest)
    if sha256 is not None:
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest != sha256:
            dest.unlink()
            raise RuntimeError(f"sha256 mismatch for {url}: got {digest}, expected {sha256}")
    return dest


def local_to_utc(ts: pd.Series, tz: str) -> pd.Series:
    """Naive local timestamps -> naive UTC (what clickhouse-connect writes to DateTime('UTC'))."""
    return (
        ts.dt.tz_localize(tz, ambiguous="raise", nonexistent="raise")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )


def day_end_utc(dates: pd.Series, tz: str) -> pd.Series:
    """Local midnight ending each date, in naive UTC: when a daily total becomes final."""
    return local_to_utc(pd.to_datetime(dates) + pd.Timedelta(days=1), tz)


def day_start_utc(dates: pd.Series, tz: str) -> pd.Series:
    """Local midnight starting each date, in naive UTC."""
    return local_to_utc(pd.to_datetime(dates), tz)


def reload_table(table: str, df: pd.DataFrame, schema_file: str) -> int:
    """Create the schema, truncate ``table``, insert ``df`` and check the stored row count."""
    db.run_sql_file(schema_file)
    db.command(f"TRUNCATE TABLE {table}")
    written = db.insert_df(table, df)
    stored = int(db.command(f"SELECT count() FROM {table}"))
    if stored != len(df):
        raise RuntimeError(f"{table} holds {stored} rows, expected {len(df)}")
    return written
