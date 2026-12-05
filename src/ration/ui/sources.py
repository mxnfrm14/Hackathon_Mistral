"""Where the dashboard gets its rounds: the JSON files the backend wrote.

``ration.agents.round2`` writes one ``<run_id>.json`` per round under ``data/runs/``
(override with ``RATION_RUNS_DIR``). The dashboard reads them as they are. There is no
demo fixture any more: with no run on disk the screen says so and offers to launch one.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from ration.config import REPO_ROOT

from .contract import RoundRun

DEFAULT_RUNS_DIR = REPO_ROOT / "data" / "runs"


@dataclass
class LoadedRuns:
    runs: dict[str, RoundRun] = field(default_factory=dict)  # newest decision instant first
    notices: list[str] = field(default_factory=list)
    runs_dir: Path = DEFAULT_RUNS_DIR


def runs_dir() -> Path:
    return Path(os.environ.get("RATION_RUNS_DIR", DEFAULT_RUNS_DIR))


def load_runs(directory: Path | None = None) -> LoadedRuns:
    directory = directory or runs_dir()
    loaded = LoadedRuns(runs_dir=directory)
    found: list[tuple[str, float, RoundRun]] = []
    for f in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        try:
            run = RoundRun.model_validate(json.loads(f.read_text(encoding="utf-8")))
            found.append((run.as_of, f.stat().st_mtime, run))
        except (OSError, ValueError, ValidationError):
            loaded.notices.append(f"Unreadable run skipped: {f.name}")
    for _, _, run in sorted(found, key=lambda t: (t[0], t[1]), reverse=True):
        loaded.runs[run.run_id] = run
    return loaded
