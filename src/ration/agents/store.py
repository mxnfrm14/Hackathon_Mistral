"""Persist a round: JSON under data/runs/ (read by the UI), and ClickHouse when asked."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from ration.config import REPO_ROOT

from .pipeline import RoundResult

RUNS_DIR = REPO_ROOT / "data" / "runs"


def save_json(result: RoundResult, runs_dir: Path = RUNS_DIR) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{result.run_id}.json"
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=1, default=str))
    return path


def store_clickhouse(result: RoundResult) -> dict[str, int]:
    """Write forecasts and agent outputs. Needs CLICKHOUSE_* in .env."""
    from ration import db

    db.run_sql_file("sql/010_agent_round.sql")
    fc_rows = [
        {
            "run_id": result.run_id,
            "issued_at": s.issued_at.to_pydatetime(),
            "kind": s.kind,
            "item": s.item,
            "model": s.model,
            "model_size": s.model_size,
            "target_week": date.fromisoformat(p["target_week"]),
            "horizon_week": p["week"],
            "p10": p["p10"],
            "p50": p["p50"],
            "p90": p["p90"],
        }
        for s in result.forecasts.series.values()
        for p in s.points
    ]
    now = pd.Timestamp.now(tz="UTC").to_pydatetime()
    provenance = json.dumps(result.provenance, ensure_ascii=False)
    out_rows = []
    for name, run in result.runs.items():
        output = result.plan if name == "planner" else run.output
        out_rows.append(
            {
                "run_id": result.run_id,
                "created_at": now,
                "as_of": result.as_of.to_pydatetime(),
                "agent": name,
                "status": "PENDING_HUMAN" if name == "planner" else "BRIEF",
                "output": output.model_dump_json(),
                "input_tokens": run.usage.get("input", 0),
                "output_tokens": run.usage.get("output", 0),
                "cost_usd": run.cost_usd,
                "trace_id": run.trace_id or "",
                "provenance": provenance,
            }
        )
    return {
        "round_forecasts": db.insert_df("round_forecasts", pd.DataFrame(fc_rows)),
        "agent_outputs": db.insert_df("agent_outputs", pd.DataFrame(out_rows)),
    }
