"""Persistence of round-1 results: ClickHouse in production, memory in tests."""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from ration import db

SQL_FILE = "sql/004_forecast_round.sql"
NULLABLE = {"agent_runs": ("cost_usd",), "forecast_requests": ("last_known_week",)}


class Store(Protocol):
    def write_agent_runs(self, rows: list[dict]) -> None: ...
    def write_requests(self, rows: list[dict]) -> None: ...
    def write_forecasts(self, rows: list[dict]) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self.agent_runs: list[dict] = []
        self.requests: list[dict] = []
        self.forecasts: list[dict] = []

    def write_agent_runs(self, rows: list[dict]) -> None:
        self.agent_runs.extend(rows)

    def write_requests(self, rows: list[dict]) -> None:
        self.requests.extend(rows)

    def write_forecasts(self, rows: list[dict]) -> None:
        self.forecasts.extend(rows)


class ClickHouseStore:
    """Instantiate it BEFORE `BakeryData`: the constructor runs sql/004, which also creates the
    `stock_levels` table that `BakeryData.stock_levels()` reads (order dependency)."""

    def __init__(self) -> None:
        db.run_sql_file(SQL_FILE)  # idempotent: CREATE TABLE IF NOT EXISTS

    @staticmethod
    def _write(table: str, rows: list[dict]) -> None:
        if rows:
            df = pd.DataFrame(rows)
            for col in NULLABLE.get(table, ()):  # keep None as NULL, never float NaN
                df[col] = df[col].astype(object).where(df[col].notna(), None)
            db.insert_df(table, df)

    def write_agent_runs(self, rows: list[dict]) -> None:
        self._write("agent_runs", rows)

    def write_requests(self, rows: list[dict]) -> None:
        self._write("forecast_requests", rows)

    def write_forecasts(self, rows: list[dict]) -> None:
        self._write("forecasts", rows)


def load_forecasts(run_id: str, query=db.query_df) -> pd.DataFrame:
    return query(
        "SELECT * FROM forecasts WHERE run_id = {run_id:String} ORDER BY series_key, target_week",
        {"run_id": run_id},
    )


def latest_run(as_of: pd.Timestamp, query=db.query_df) -> str | None:
    """Latest run whose decision instant is <= `as_of` (never a run from the future)."""
    df = query(
        "SELECT run_id FROM agent_runs WHERE as_of <= {as_of:DateTime('UTC')} "
        "ORDER BY as_of DESC, created_at DESC LIMIT 1",
        {"as_of": pd.Timestamp(as_of).to_pydatetime()},
    )
    return None if df.empty else str(df["run_id"].iloc[0])
