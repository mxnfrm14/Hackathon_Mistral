"""Round 1: specialist agents plan which series Timestral must forecast; the code forecasts them.

Agents never forecast and never decide. Their requests are merged by series, each series is built
leak-free from `BakeryData` (data with `issued_at <= as_of`), forecast once, and stored.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pandas as pd

from ration.agents.calcs import upcoming_events
from ration.agents.data import BakeryData, default_as_of
from ration.agents.llm_client import LLMClient, MistralLLM, describe_error
from ration.agents.roles import ROUND1_SPECS
from ration.agents.runner import AgentError, run_agent
from ration.agents.schemas import ForecastPlan
from ration.agents.series import Series, build_series, is_stale, series_key
from ration.agents.store import ClickHouseStore, Store
from ration.agents.tools import ROUND1_TOOLS
from ration.forecast.timestral import (
    MODEL_SIZE,
    TimestralResult,
    event_covariates,
    forecast_series,
)
from ration.observability import tracing

HORIZON_WEEKS = 8
FORECAST_COLUMNS = [
    "run_id",
    "series_key",
    "kind",
    "target",
    "unit",
    "issued_at",
    "target_week",
    "p10",
    "p50",
    "p90",
    "model_size",
    "source",
]
Forecaster = Callable[[list[float | None], int, list[list[float]] | None], TimestralResult]


@dataclass
class Round1Result:
    run_id: str
    as_of: pd.Timestamp
    plans: dict[str, ForecastPlan]
    errors: dict[str, str]
    requests: list[dict]
    forecasts: pd.DataFrame
    cost_usd: float | None
    trace_ids: dict[str, str] = field(default_factory=dict)


def _task_message(as_of: pd.Timestamp) -> str:
    events = upcoming_events(as_of, HORIZON_WEEKS)
    return (
        f"Decision instant: {as_of.isoformat()} (UTC). Forecast horizon: {HORIZON_WEEKS} weeks.\n"
        "Only data known at that instant is visible to you. Some data is simulated, assumed or "
        "fictional (flagged in the tool outputs): never present it as measured.\n"
        f"Upcoming events within the horizon: {json.dumps(events)}\n"
        "Choose the series Timestral must forecast for your domain, and state your metrics."
    )


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def missing_events(plan: ForecastPlan, event_names: list[str]) -> list[str]:
    """Upcoming events the plan does not name in `events_considered` (critical rule)."""
    listed = " | ".join(_norm(e) for e in plan.events_considered)
    return [e for e in event_names if _norm(e) not in listed]


def _events_check(as_of: pd.Timestamp) -> Callable[[ForecastPlan], str | None]:
    names = list(dict.fromkeys(e["event"] for e in upcoming_events(as_of, HORIZON_WEEKS)))

    def check(plan: ForecastPlan) -> str | None:
        missing = missing_events(plan, names)
        if not missing:
            return None
        return (
            f"events_considered must name every event in the horizon, using these exact names: "
            f"{names}. Missing: {missing}"
        )

    return check


def _decision_week(as_of: pd.Timestamp) -> datetime:
    day = as_of.normalize().tz_localize(None) if as_of.tzinfo else as_of.normalize()
    return (day - pd.Timedelta(days=day.weekday())).to_pydatetime()


def _merge_requests(plans: dict[str, ForecastPlan], order: list[str]) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for name in order:
        plan = plans.get(name)
        if plan is None:
            continue
        for req in plan.requests:
            key = series_key(req.kind, req.target)
            row = merged.setdefault(
                key, {"kind": req.kind, "target": req.target, "requested_by": [], "reasons": []}
            )
            if name not in row["requested_by"]:
                row["requested_by"].append(name)
            row["reasons"].append(f"{name}: {req.reason}")
    return merged


def _forecast_one(
    key: str,
    entry: dict,
    series: Series,
    as_of: pd.Timestamp,
    decision_week,
    forecaster: Forecaster,
    run_id: str,
    issued_at: datetime,
) -> tuple[dict, list[dict]]:
    row = {
        "run_id": run_id,
        "series_key": key,
        "kind": entry["kind"],
        "target": entry["target"],
        "requested_by": entry["requested_by"],
        "reasons": entry["reasons"],
        "status": "forecast",
        "detail": "",
        "n_history": 0,
        "last_known_week": series.last_known_week,
        "unmapped_unit_share": series.unmapped_unit_share,
        "simulated_share": series.simulated_share,
        "is_assumption_based": int(series.is_assumption_based),
    }
    if is_stale(series, as_of):
        row["status"] = "skipped"
        row["detail"] = (
            f"stale: last known week is {series.last_known_week}, "
            "more than 13 weeks before the decision instant"
        )
        return row, []
    known = [i for i, v in enumerate(series.values) if v is not None]
    if len(known) < 2:
        row["status"] = "skipped"
        row["detail"] = f"fewer than 2 known points ({len(known)})"
        return row, []
    first, last = known[0], known[-1]
    values = series.values[first : last + 1]  # gaps inside stay None; edges are trimmed
    row["n_history"] = len(values)
    try:
        gap = max(0, (decision_week - series.weeks[last]).days // 7 - 1)
        length = gap + HORIZON_WEEKS
        covariates = event_covariates(series.weeks[first], len(values), length)
        result = forecaster(values, length, covariates)
        paths = [result.quantile(q) for q in (0.1, 0.5, 0.9)]
        if any(len(p) < length for p in paths):
            raise ValueError(
                f"forecaster returned {min(len(p) for p in paths)} steps, expected {length}"
            )
        p10, p50, p90 = (p[gap : gap + HORIZON_WEEKS] for p in paths)
        if not all(math.isfinite(float(v)) for p in (p10, p50, p90) for v in p):
            raise ValueError("forecaster returned a non-finite quantile")
        rows = [
            {
                "run_id": run_id,
                "series_key": key,
                "kind": entry["kind"],
                "target": entry["target"],
                "unit": series.unit,
                "issued_at": issued_at,
                "target_week": decision_week + timedelta(weeks=i),
                # keep the band ordered: quantiles can cross by a hair
                "p10": min(float(p10[i]), float(p50[i])),
                "p50": float(p50[i]),
                "p90": max(float(p90[i]), float(p50[i])),
                "model_size": MODEL_SIZE,
                "source": "timestral",
            }
            for i in range(HORIZON_WEEKS)
        ]
    except Exception as exc:  # one series failing must not stop the round
        row["status"] = "failed"
        row["detail"] = f"{type(exc).__name__}: {exc}"
        return row, []
    return row, rows


def _process_series(
    key: str,
    entry: dict,
    cache: dict[tuple[str, str], Series],
    data: BakeryData,
    as_of: pd.Timestamp,
    decision_week,
    forecaster: Forecaster,
    run_id: str,
    issued_at: datetime,
) -> tuple[dict, list[dict]]:
    """Build (memoised) and forecast one series; an unbuildable series becomes a failed row."""
    ck = (entry["kind"], entry["target"])
    try:
        if ck not in cache:
            cache[ck] = build_series(data, *ck)
    except Exception as exc:  # an unbuildable series must not abort the round
        row = {
            "run_id": run_id,
            "series_key": key,
            "kind": entry["kind"],
            "target": entry["target"],
            "requested_by": entry["requested_by"],
            "reasons": entry["reasons"],
            "status": "failed",
            "detail": f"build_series {type(exc).__name__}: {exc}",
            "n_history": 0,
            "last_known_week": None,
            "unmapped_unit_share": 0.0,
            "simulated_share": 0.0,
            "is_assumption_based": 0,
        }
        return row, []
    return _forecast_one(key, entry, cache[ck], as_of, decision_week, forecaster, run_id, issued_at)


def run_round1(
    as_of: pd.Timestamp,
    llm: LLMClient,
    data: BakeryData,
    store: Store,
    forecaster: Forecaster = forecast_series,
    agents: list[str] | None = None,
    run_id: str | None = None,
) -> Round1Result:
    run_id = run_id or uuid.uuid4().hex
    names = agents or list(ROUND1_SPECS)
    unknown = [n for n in names if n not in ROUND1_SPECS]
    if unknown:
        raise ValueError(f"unknown agents {unknown}; valid: {sorted(ROUND1_SPECS)}")
    now = datetime.now(UTC)
    issued_at = as_of.to_pydatetime()
    task = _task_message(as_of)
    events_check = _events_check(as_of)

    def run_one(name: str):
        try:
            return run_agent(
                ROUND1_SPECS[name],
                task,
                llm,
                ROUND1_TOOLS,
                data,
                session_id=run_id,
                forced_fields={"agent": name},
                output_check=events_check,
            )
        except Exception as exc:  # one agent failing (API error, tool bug...) must not abort
            return (
                exc if isinstance(exc, AgentError) else AgentError(describe_error(exc))
            )

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        outcomes = dict(zip(names, pool.map(run_one, names), strict=True))

    plans: dict[str, ForecastPlan] = {}
    errors: dict[str, str] = {}
    trace_ids: dict[str, str] = {}
    costs: list[float] = []
    run_rows: list[dict] = []
    for name in names:
        out = outcomes[name]
        base = {
            "run_id": run_id,
            "round": 1,
            "agent": name,
            "as_of": issued_at,
            "created_at": now,
        }
        if isinstance(out, AgentError):
            errors[name] = str(out)
            if out.trace_id:
                trace_ids[name] = out.trace_id
            if out.cost_usd is not None:  # a failed agent still spent tokens
                costs.append(out.cost_usd)
            run_rows.append(
                {
                    **base,
                    "status": "error",
                    "plan_json": "",
                    "error": str(out),
                    "usage_json": json.dumps(out.usage),
                    "cost_usd": out.cost_usd,
                    "trace_id": out.trace_id or "",
                }
            )
            continue
        plans[name] = out.output
        if out.trace_id:
            trace_ids[name] = out.trace_id
        if out.cost_usd is not None:
            costs.append(out.cost_usd)
        run_rows.append(
            {
                **base,
                "status": "ok",
                "plan_json": out.output.model_dump_json(),
                "error": "",
                "usage_json": json.dumps(out.usage),
                "cost_usd": out.cost_usd,
                "trace_id": out.trace_id or "",
            }
        )

    merged = _merge_requests(plans, names)
    decision_week = _decision_week(as_of).date()
    cache: dict[tuple[str, str], Series] = {}
    request_rows: list[dict] = []
    forecast_rows: list[dict] = []
    total_cost = sum(costs) if costs else None
    with tracing.agent_trace(
        "round1.orchestrator", session_id=run_id, input={"run_id": run_id, "series": list(merged)}
    ) as root:
        if tracing.enabled() and (tid := tracing.current_trace_id()):
            trace_ids["orchestrator"] = tid
        for key, entry in merged.items():
            with tracing.span(
                f"round1.forecast.{key}",
                as_type="tool",
                input={"requested_by": entry["requested_by"]},
            ) as obs:
                row, rows = _process_series(
                    key, entry, cache, data, as_of, decision_week, forecaster, run_id, issued_at
                )
                if obs is not None:
                    obs.update(
                        output={"status": row["status"], "detail": row["detail"], "rows": len(rows)}
                    )
            request_rows.append(row)
            forecast_rows.extend(rows)
        if root is not None:
            by_status: dict[str, int] = {}
            for r in request_rows:
                by_status[r["status"]] = by_status.get(r["status"], 0) + 1
            root.update(
                output={
                    "run_id": run_id,
                    "agents": {n: ("error" if n in errors else "ok") for n in names},
                    "series_by_status": by_status,
                    "forecast_rows": len(forecast_rows),
                    "cost_usd": total_cost,
                }
            )

    # agent_runs last: it is what `latest_run` reads, so a run only becomes visible once its
    # forecasts are stored.
    store.write_forecasts(forecast_rows)
    store.write_requests(request_rows)
    store.write_agent_runs(run_rows)
    tracing.flush()
    return Round1Result(
        run_id=run_id,
        as_of=as_of,
        plans=plans,
        errors=errors,
        requests=request_rows,
        forecasts=pd.DataFrame(forecast_rows, columns=FORECAST_COLUMNS),
        cost_usd=total_cost,
        trace_ids=trace_ids,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run round 1 (agents plan, Timestral forecasts).")
    parser.add_argument("--as-of", help="decision date YYYY-MM-DD (06:00 UTC); default: auto")
    parser.add_argument("--agents", help="comma-separated agent names; default: all")
    args = parser.parse_args(argv)
    as_of = (
        pd.Timestamp(args.as_of).normalize().tz_localize("UTC") + pd.Timedelta(hours=6)
        if args.as_of
        else default_as_of()
    )
    agents = [a.strip() for a in args.agents.split(",")] if args.agents else None
    # Order matters: ClickHouseStore() creates the tables (incl. stock_levels) that BakeryData
    # reads later, so the store is built first.
    store = ClickHouseStore()
    data = BakeryData(as_of)
    res = run_round1(as_of, MistralLLM(), data, store, agents=agents)
    print(f"run_id: {res.run_id}\nas_of:  {as_of.isoformat()}")
    for name in agents or ROUND1_SPECS:
        print(f"agent {name}: " + (f"ERROR {res.errors[name]}" if name in res.errors else "ok"))
    for r in res.requests:
        extra = f" ({r['detail']})" if r["detail"] else ""
        print(f"series {r['series_key']} [{', '.join(r['requested_by'])}]: {r['status']}{extra}")
    cost = "n/a" if res.cost_usd is None else f"${res.cost_usd:.4f}"
    print(f"forecast rows: {len(res.forecasts)}  total agent cost: {cost}")
    for name, tid in res.trace_ids.items():
        if url := tracing.trace_url(tid):
            print(f"trace {name}: {url}")


if __name__ == "__main__":
    main()
