"""Run one agent round.

    uv run python -m ration.agents.round2 --round1 latest       # real data, round-1 forecasts
    uv run python -m ration.agents.round2 --round1 <run_id>
    uv run python -m ration.agents.round2                       # real data, live Timestral
    uv run python -m ration.agents.round2 --as-of 2026-12-07
    uv run python -m ration.agents.round2 --as-of 2021-12-13 --fixture
    uv run python -m ration.agents.round2 --as-of 2021-12-13 --provider mypkg.module:MyProvider

--round1 reads the real bakery tables and the forecasts round 1 stored in ClickHouse: the
decision instant is that run's, and Timestral is not called again. Otherwise the round reads
the real bakery tables (`BakeryProvider`) and asks Timestral for its own forecasts; `--fixture`
switches to the SYNTHETIC fixture bakery (offline data, labelled so in the output).
Mistral is called for real (costs tokens). Writes data/runs/<run_id>.json.
"""

from __future__ import annotations

import argparse
import importlib
import json

from .launch import decision_instant, launch_round


def _provider(spec: str | None, fixture: bool):
    if fixture:
        from .fixture import FixtureBakeryProvider

        return FixtureBakeryProvider()
    if not spec:
        return None  # launch_round builds the real BakeryProvider
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr)()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--as-of", help="decision date (Monday), YYYY-MM-DD; default: next Monday")
    source = ap.add_mutually_exclusive_group()
    source.add_argument(
        "--round1",
        metavar="RUN_ID",
        help="read the forecasts of this round-1 run ('latest': the newest one, not after "
        "--as-of when given) and the real bakery data",
    )
    source.add_argument("--provider", help="module:Class implementing DataProvider")
    source.add_argument("--fixture", action="store_true", help="SYNTHETIC fixture bakery")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--clickhouse", action="store_true", help="also write to ClickHouse")
    args = ap.parse_args(argv)

    if args.round1:
        from .round1_provider import load_round1

        provider, forecasts = load_round1(
            None if args.round1 == "latest" else args.round1,
            not_after=decision_instant(args.as_of) if args.as_of else None,
        )
        print(f"round 1: {forecasts.source}, {len(forecasts.series)} stored forecast series")
        result, path = launch_round(
            provider.as_of, provider=provider, forecasts=forecasts, clickhouse=args.clickhouse
        )
    else:
        provider = _provider(args.provider, args.fixture)
        if provider is not None and not args.as_of:
            ap.error("--as-of is required with --fixture or --provider")
        result, path = launch_round(
            decision_instant(args.as_of) if args.as_of else None,
            provider=provider,
            horizon_weeks=args.horizon,
            clickhouse=args.clickhouse,
        )
    if args.clickhouse:
        print("clickhouse: forecasts and agent outputs written")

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
