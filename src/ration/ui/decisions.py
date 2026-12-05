"""Write the merchant's decision. Nothing is ordered: this is a log line, nothing else."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

DEFAULT_PATH = Path("data/decisions.jsonl")

Status = Literal["APPROVED", "REJECTED"]


def record_decision(
    *,
    scenario: str,
    product: str,
    run_date: str,
    recommended_decision: str,
    status: Status,
    approved_by: str,
    note: str,
    modified: bool,
    plan: dict[int, float],
    validators: dict[str, bool],
    source: str,
    path: Path | None = None,
) -> dict:
    path = path or Path(os.environ.get("RATION_DECISIONS_PATH", DEFAULT_PATH))
    row = {
        "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_date": run_date,
        "scenario": scenario,
        "product": product,
        "recommended_decision": recommended_decision,
        "status": status,
        "modified": modified,
        "approved_by": approved_by,
        "note": note,
        "plan": [{"week": w, "kg": kg} for w, kg in sorted(plan.items())],
        "validators": validators,
        "data_source": source,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row
