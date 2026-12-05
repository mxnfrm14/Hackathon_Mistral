"""Where the UI gets its ``DemoRun`` objects: frozen fixtures or the real pipeline.

The UI never runs the pipeline and never calls an LLM. In backend mode it reads the
JSON files the pipeline already wrote (``RATION_RUNS_DIR``, default ``data/runs/``),
in either shape:

- a ``DemoRun`` (has a ``conclusion`` key), or
- the raw ``PipelineResult.to_dict()`` of ``agents/`` (has a ``final`` key), which is
  adapted here. That output does not carry forecasts or product parameters yet:
  the screen then shows what it can and says what is missing.

If the backend has nothing readable, the UI falls back to the fixtures and says so.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from .contract import DemoRun

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "demo_week.json"
DEFAULT_RUNS_DIR = Path("data/runs")
SCENARIO_ORDER = ("fete", "refus", "silence")


@dataclass
class LoadedRuns:
    runs: dict[str, DemoRun]
    source: str  # "fixtures" or "backend"
    notices: list[str] = field(default_factory=list)


def _order(runs: dict[str, DemoRun]) -> dict[str, DemoRun]:
    keys = [k for k in SCENARIO_ORDER if k in runs] + sorted(
        k for k in runs if k not in SCENARIO_ORDER
    )
    return {k: runs[k] for k in keys}


def load_fixtures(path: Path = FIXTURE_PATH, run_date: str | None = None) -> LoadedRuns:
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = {k: DemoRun.model_validate(v) for k, v in data["scenarios"].items()}
    if run_date:
        for r in runs.values():
            r.run_date = run_date
    return LoadedRuns(_order(runs), "fixtures")


def adapt_pipeline_result(d: dict, name: str = "") -> DemoRun:
    """Map ``PipelineResult.to_dict()`` (agents/) onto the display contract."""
    challenge = d.get("challenge") or None
    if challenge:
        objections = challenge.get("objections") or []
        challenge = {
            "stance": challenge.get("stance", "AGREE"),
            "summary": f"Contrarian: {challenge.get('stance', 'AGREE')}, "
            f"{len(objections)} objection(s).",
            "objections": [
                f"{o.get('claim', '')} : {o.get('counter_argument', '')}" for o in objections
            ],
        }
    briefs = d.get("briefs") or {}
    return DemoRun.model_validate(
        {
            "scenario": name,
            "title": d.get("title") or d.get("product", name),
            "run_date": d.get("run_date") or d["as_of"],
            "product": d["product"],
            "is_synthetic": d.get("is_synthetic", True),
            "product_params": d.get("product_params"),
            "forecasts": d.get("forecasts") or [],
            "events": d.get("events") or [],
            "briefs": list(briefs.values()) if isinstance(briefs, dict) else briefs,
            "conclusion": d["final"],
            "challenge": challenge,
            "run_cost_eur": d.get("cost_eur"),
            "langfuse_trace_ids": {k: v for k, v in (d.get("trace_ids") or {}).items() if v},
            "langfuse_trace_urls": d.get("trace_urls") or {},
        }
    )


def load_backend(runs_dir: Path | None = None) -> LoadedRuns:
    runs_dir = runs_dir or Path(os.environ.get("RATION_RUNS_DIR", DEFAULT_RUNS_DIR))
    runs: dict[str, DemoRun] = {}
    notices: list[str] = []
    files = sorted(runs_dir.glob("*.json")) if runs_dir.is_dir() else []
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            run = (
                DemoRun.model_validate(d) if "conclusion" in d else adapt_pipeline_result(d, f.stem)
            )
            runs[run.scenario or f.stem] = run
        except (OSError, ValueError, KeyError, ValidationError):
            notices.append(f"Unreadable run skipped: {f.name}")
    if not runs:
        fallback = load_fixtures()
        fallback.notices = notices + [f"No pipeline run in {runs_dir}/: showing the demo runs."]
        return fallback
    return LoadedRuns(_order(runs), "backend", notices)


def load_runs(demo: bool, run_date: str | None = None) -> LoadedRuns:
    return load_fixtures(run_date=run_date) if demo else load_backend()
