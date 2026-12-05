"""Run one round on the real bakery data and persist it. Used by the CLI and by the UI.

Costs tokens: it calls Timestral and Mistral. Nothing is ordered; the plan is PENDING_HUMAN.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ration.forecast.base import as_utc

from .data import DataProvider
from .forecasts import HORIZON_WEEKS, ForecastSet
from .llm_client import LLMClient
from .pipeline import RoundResult, run_round
from .store import RUNS_DIR, save_json, store_clickhouse

DECISION_HOUR_UTC = 6


def decision_instant(day: object) -> pd.Timestamp:
    """A calendar day (YYYY-MM-DD) as the decision instant: that day, 06:00 UTC."""
    return as_utc(pd.Timestamp(day).normalize().tz_localize("UTC")) + pd.Timedelta(
        hours=DECISION_HOUR_UTC
    )


def failure_reason(exc: BaseException) -> str:
    """Why a round failed, in one line the operator can act on (the console has the rest)."""
    from ration.agents.llm_client import describe_error

    text = str(exc).strip()
    if isinstance(exc, RuntimeError | ValueError) and text:
        return text[:400]  # our own errors already say what is wrong and what to do
    return describe_error(exc)


def launch_from_round1(
    run_id: str | None = None,
    *,
    not_after: pd.Timestamp | None = None,
    llm: LLMClient | None = None,
    clickhouse: bool = False,
    runs_dir: Path = RUNS_DIR,
) -> tuple[RoundResult, Path]:
    """The product path: evaluate the forecasts round 1 stored (default: its latest run).

    Timestral is not called, so this works while the Timestral API is down. The decision
    instant is the round-1 run's own.
    """
    from .round1_provider import load_round1

    provider, forecasts = load_round1(run_id, not_after=not_after)
    return launch_round(
        provider.as_of,
        provider=provider,
        forecasts=forecasts,
        llm=llm,
        clickhouse=clickhouse,
        runs_dir=runs_dir,
    )


def launch_round(
    as_of: pd.Timestamp | None = None,
    *,
    provider: DataProvider | None = None,
    forecasts: ForecastSet | None = None,
    llm: LLMClient | None = None,
    horizon_weeks: int = HORIZON_WEEKS,
    clickhouse: bool = False,
    runs_dir: Path = RUNS_DIR,
) -> tuple[RoundResult, Path]:
    """`provider=None` reads the real tables (`BakeryProvider`); `as_of=None` takes the Monday
    after the last known sale. `forecasts` given (round 1's stored forecasts): Timestral is
    not called again."""
    if llm is None:
        from .llm_client import MistralLLM

        llm = MistralLLM()
    if provider is None:
        from .bakery_provider import BakeryProvider

        provider = BakeryProvider(as_of)
        as_of = provider.as_of
    if as_of is None:
        raise ValueError("as_of is required with a custom provider")
    result = run_round(provider, as_of, llm, horizon_weeks=horizon_weeks, forecasts=forecasts)
    path = save_json(result, runs_dir)
    if clickhouse:
        store_clickhouse(result)
    return result, path
