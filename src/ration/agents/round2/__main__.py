"""Run one agent round.

    uv run python -m ration.agents.round2                       # real data, next Monday
    uv run python -m ration.agents.round2 --as-of 2026-12-07
    uv run python -m ration.agents.round2 --as-of 2021-12-13 --fixture
    uv run python -m ration.agents.round2 --as-of 2021-12-13 --provider mypkg.module:MyProvider

By default the round reads the real bakery tables in ClickHouse (`BakeryProvider`). `--fixture`
switches to the SYNTHETIC fixture bakery (offline data, labelled so in the output).
Calls Timestral and Mistral for real (costs tokens). Writes data/runs/<run_id>.json.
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
    source.add_argument("--provider", help="module:Class implementing DataProvider")
    source.add_argument("--fixture", action="store_true", help="SYNTHETIC fixture bakery")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--clickhouse", action="store_true", help="also write to ClickHouse")
    args = ap.parse_args(argv)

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
