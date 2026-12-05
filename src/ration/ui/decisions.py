"""Write the merchant's decision. Nothing is ordered: this is a log line, nothing else."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from ration.config import REPO_ROOT

from .checks import PlanLine
from .contract import RoundRun

DEFAULT_PATH = REPO_ROOT / "data" / "decisions.jsonl"

Status = Literal["APPROVED", "REJECTED"]


def record_decision(
    *,
    run: RoundRun,
    lines: list[PlanLine],
    status: Status,
    approved_by: str,
    note: str,
    warnings: list[str],
    path: Path | None = None,
) -> dict:
    path = path or Path(os.environ.get("RATION_DECISIONS_PATH", DEFAULT_PATH))
    row = {
        "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_id": run.run_id,
        "as_of": run.as_of,
        "recommended_decision": run.plan.decision,
        "status": status,
        "modified": any(ln.modified for ln in lines),
        "approved_by": approved_by,
        "note": note,
        "lines": [
            {
                "kind": ln.rec.kind,
                "item": ln.rec.item,
                "week": ln.rec.week,
                "unit": ln.rec.unit,
                "recommended_quantity": ln.rec.quantity,
                "quantity": ln.qty if ln.kept else 0.0,
                "kept": ln.kept,
            }
            for ln in lines
        ],
        "warnings": warnings,
        "data_not_real": run.not_real(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row
