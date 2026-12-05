"""ClickHouse access. Every module goes through these functions, never through a raw client.

Usage:
    from ration import db

    df = db.query_df("SELECT * FROM purchase_prices WHERE issued_at <= {t:DateTime}", {"t": as_of})
    db.insert_df("purchase_prices", df)
    db.run_sql_file("sql/001_schema.sql")

Inside an agent trace, each call is recorded as a Langfuse span.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from clickhouse_connect import get_client
from clickhouse_connect.driver.client import Client

from ration.config import PROJECT_ROOT, get_settings
from ration.observability.tracing import span

__all__ = [
    "command",
    "get_clickhouse",
    "insert_df",
    "ping",
    "query_df",
    "query_rows",
    "run_sql_file",
]


def _connect(database: str | None) -> Client:
    s = get_settings()
    s.require("clickhouse_host", "clickhouse_password")
    return get_client(
        host=s.clickhouse_host,
        port=s.clickhouse_port,
        username=s.clickhouse_user,
        password=s.clickhouse_password,
        database=database,
        secure=s.clickhouse_secure,
        # No server session: agents query from several threads on this one shared client, and a
        # session id makes ClickHouse reject concurrent queries. No temp tables are used.
        autogenerate_session_id=False,
    )


@lru_cache(maxsize=1)
def get_clickhouse() -> Client:
    """Shared client bound to CLICKHOUSE_DATABASE, created on first use if missing."""
    database = get_settings().clickhouse_database
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", database):
        raise ValueError(f"Invalid CLICKHOUSE_DATABASE name: {database!r}")
    bootstrap = _connect(database=None)
    try:
        bootstrap.command(f"CREATE DATABASE IF NOT EXISTS {database}")
    finally:
        bootstrap.close()
    return _connect(database=database)


def ping() -> bool:
    return get_clickhouse().ping()


def query_df(sql: str, parameters: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run a SELECT and return a DataFrame. Use {name:Type} placeholders, never f-strings."""
    with span("clickhouse.query", input={"sql": sql, "parameters": parameters}) as obs:
        df = get_clickhouse().query_df(sql, parameters=parameters)
        if obs is not None:
            obs.update(output={"rows": len(df), "columns": list(df.columns)})
        return df


def query_rows(sql: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run a SELECT and return a list of dicts (handy for LLM tool outputs)."""
    with span("clickhouse.query", input={"sql": sql, "parameters": parameters}) as obs:
        result = get_clickhouse().query(sql, parameters=parameters)
        rows = [dict(zip(result.column_names, r, strict=True)) for r in result.result_rows]
        if obs is not None:
            obs.update(output={"rows": len(rows)})
        return rows


def command(sql: str, parameters: dict[str, Any] | None = None) -> Any:
    """Run DDL or a statement that returns a single value."""
    with span("clickhouse.command", input={"sql": sql}):
        return get_clickhouse().command(sql, parameters=parameters)


def insert_df(table: str, df: pd.DataFrame) -> int:
    """Insert a DataFrame (column names must match the table). Returns rows written."""
    with span("clickhouse.insert", input={"table": table, "rows": len(df)}):
        summary = get_clickhouse().insert_df(table, df)
        return summary.written_rows


def run_sql_file(path: str | Path) -> int:
    """Execute each `;`-separated statement of a .sql file. Returns the statement count.

    Statements are split on `;` at line ends, so keep one statement per block and no
    `;` inside string literals.
    """
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    text = re.sub(r"--[^\n]*", "", path.read_text())
    statements = [s.strip() for s in re.split(r";\s*\n|;\s*$", text) if s.strip()]
    for stmt in statements:
        command(stmt)
    return len(statements)
