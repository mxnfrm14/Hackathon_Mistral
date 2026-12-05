"""Run one agent round.

    uv run python -m ration.agents.round2 --round1 latest        # real data, round-1 forecasts
    uv run python -m ration.agents.round2 --round1 <run_id>
    uv run python -m ration.agents.round2 --as-of 2021-12-13     # SYNTHETIC fixture
    uv run python -m ration.agents.round2 --as-of 2021-12-13 --provider mypkg.module:MyProvider

--round1 reads the real bakery tables and the forecasts round 1 stored in ClickHouse: the
decision instant is that run's, and Timestral is not called again. Without it, the SYNTHETIC
fixture (or --provider) is forecast live by Timestral. Mistral is called for real (costs
tokens). Writes data/runs/<run_id>.json.
"""

from __future__ import annotations

import argparse
import importlib
import json

import pandas as pd

from .fixture import FixtureBakeryProvider
from .llm_client import MistralLLM
from .pipeline import run_round
from .store import save_json, store_clickhouse


def _provider(spec: str | None):
    if not spec:
        return FixtureBakeryProvider()
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr)()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--as-of", help="decision date (Monday), YYYY-MM-DD")
    ap.add_argument(
        "--round1",
        metavar="RUN_ID",
        help="read the forecasts of this round-1 run ('latest': the newest one, not after "
        "--as-of when given) and the real bakery data",
    )
    ap.add_argument("--provider", help="module:Class implementing DataProvider")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--clickhouse", action="store_true", help="also write to ClickHouse")
    args = ap.parse_args(argv)

    as_of = None
    if args.as_of:
        as_of = pd.Timestamp(args.as_of).tz_localize("UTC") + pd.Timedelta(hours=6)
    if args.round1:
        from .bakery_provider import load_round1

        provider, forecasts = load_round1(
            None if args.round1 == "latest" else args.round1, not_after=as_of
        )
        print(f"round 1: {forecasts.source}, {len(forecasts.series)} stored forecast series")
        result = run_round(provider, provider.as_of, MistralLLM(), forecasts=forecasts)
    elif as_of is None:
        ap.error("give --round1 (real data) or --as-of (synthetic fixture)")
    else:
        result = run_round(
            _provider(args.provider), as_of, MistralLLM(), horizon_weeks=args.horizon
        )
    path = save_json(result)
    if args.clickhouse:
        print("clickhouse:", store_clickhouse(result))

    plan = result.plan
    print(f"\nrun {result.run_id}  as_of {result.as_of.isoformat()}  -> {path}")
    print(
        "not real data:",
        [k for k, v in result.provenance.items() if not v.lower().startswith("real")],
    )
    if result.events_note:
        print("\nEVENTS:", result.events_note.summary)
    print("\nBRIEFS:")
    for name, b in result.briefs.items():
        chosen = ", ".join(m.metric for m in b.metrics_chosen)
        print(f"  {name:14} {b.verdict.value:8} metrics: {chosen}")
    for name, err in result.errors.items():
        print(f"  {name:14} FAILED   {err}")
    print(f"\nPLAN: {plan.decision.value}  ({plan.status})\n  {plan.summary}")
    for r in plan.recommendations:
        print(
            f"  [{r.priority}] {r.kind} {r.item}: {r.quantity:g} {r.unit} by week {r.week}"
            f" - {r.action}"
        )
    for n in plan.guard_notes:
        print("  guard:", n)
    print("\nusage:", json.dumps(result.usage), " cost_usd:", result.cost_usd)


if __name__ == "__main__":
    main()
