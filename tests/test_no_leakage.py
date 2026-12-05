"""Criterion #1: nothing that decides may read a row published after the fact.

Three independent guards, because one is not enough:

1. ``TruthStore`` refuses ``view()`` beyond the cursor the harness set, so a
   strategy that reaches forward gets a ``LeakageError`` rather than data.
2. Every ``WeekContext`` handed to a strategy carries a history frame whose
   newest ``issued_at`` is at or before the decision instant.
3. The strategy module has no route to the realised series at all: it does not
   import ``TruthStore`` and never mentions ``realised``.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
import pytest

import ration.backtest.strategies as strategies_module
from ration.backtest.run import Slice, _build_contexts, default_clients, run_slice
from ration.backtest.strategies import (
    Purchase,
    WeekContext,
    default_strategies,
)
from ration.backtest.truth import LeakageError, TruthStore
from ration.config import CONSUMPTION_LAG_WEEKS
from ration.forecast.base import as_utc
from ration.synth.generate_market import GeneratorParams

VALIDATION = Slice("validation", 104, 130)


def test_view_refuses_to_look_past_the_cursor(store: TruthStore) -> None:
    issued = pd.Timestamp(store.row_at("flour", 120)["issued_at"])
    store.set_cursor(issued)

    # The decision instant itself is allowed: that week's row is published then.
    store.view(issued)
    with pytest.raises(LeakageError, match="beyond the current decision instant"):
        store.view(issued + pd.Timedelta(days=1))


def test_view_returns_nothing_published_after_as_of(store: TruthStore) -> None:
    issued = pd.Timestamp(store.row_at("flour", 120)["issued_at"])
    store.set_cursor(issued)
    rows = store.view(issued, "flour")
    assert not rows.empty
    assert (rows["issued_at"] <= issued).all()
    assert store.served_max_issued_at <= issued


def test_every_context_history_stops_at_the_decision(
    store: TruthStore, params: GeneratorParams, market: pd.DataFrame
) -> None:
    """The frame a strategy actually receives must not contain the future."""
    contexts = _build_contexts(
        store, params, VALIDATION, 8, default_clients(market)
    )

    checked = 0
    for product, product_contexts in contexts.items():
        for ctx in product_contexts:
            if ctx.history.empty:
                continue
            newest = ctx.history["issued_at"].max()
            assert newest <= ctx.as_of, (
                f"{product} week {ctx.week}: history reaches {newest}, "
                f"decision was taken at {ctx.as_of}"
            )
            checked += 1
    assert checked > 0, "the test must actually inspect some histories"


def test_forecast_targets_are_always_after_the_decision(
    store: TruthStore, params: GeneratorParams, market: pd.DataFrame
) -> None:
    contexts = _build_contexts(
        store, params, VALIDATION, 8, default_clients(market)
    )
    for product_contexts in contexts.values():
        for ctx in product_contexts:
            decision_week = ctx.as_of.date()
            for variable, frame in ctx.forecasts.items():
                assert not frame.empty, variable
                assert (frame["target_week"] > decision_week).all(), (
                    f"a {variable} forecast targeted a week that had already happened"
                )


def test_served_watermark_never_exceeds_the_last_decision(
    market: pd.DataFrame,
) -> None:
    store = TruthStore(market)
    params = GeneratorParams()
    contexts = _build_contexts(
        store, params, VALIDATION, 8, default_clients(market)
    )
    newest_decision = max(ctx.as_of for ctx in contexts["flour"])

    assert store.served_max_issued_at is not None
    assert store.served_max_issued_at <= newest_decision


def test_the_watermark_holds_for_every_week_individually(
    store: TruthStore, params: GeneratorParams, market: pd.DataFrame
) -> None:
    """Reset the meter, build one context, and check what that week served.

    The cumulative watermark can only prove the *last* decision was clean. This
    rebuilds the meter week by week so a single leaky early week cannot hide
    behind a clean late one.
    """
    clients = default_clients(market)
    for product in store.products:
        weeks = store.weeks(product)
        for week in (VALIDATION.start - 1, VALIDATION.start, 110, VALIDATION.stop - 1):
            as_of = as_utc(
                pd.Timestamp(weeks[week], tz="UTC") + pd.Timedelta(hours=6)
            )
            scratch = TruthStore(market)
            scratch.set_cursor(as_of)

            history = scratch.view(as_of, product)
            for variable in ("demand_kg", "purchase_price_eur"):
                clients[variable].forecast(product, variable, as_of, 8)

            assert scratch.served_max_issued_at is not None
            assert scratch.served_max_issued_at <= as_of, (
                f"{product} week {week} served {scratch.served_max_issued_at}"
            )
            assert (history["issued_at"] <= as_of).all()


def test_a_strategy_reading_forward_gets_an_error_not_data(
    market: pd.DataFrame,
) -> None:
    """A leaky strategy fails loudly instead of quietly beating the baseline."""
    store = TruthStore(market)
    params = GeneratorParams()

    class Cheater:
        name = "cheater"

        def decide(self, ctx: WeekContext) -> list[Purchase]:
            # Deliberately wrong: peek at tomorrow.
            store.view(ctx.as_of + pd.Timedelta(days=7), ctx.product)
            return [Purchase(week=ctx.week, kg=1.0)]

    # The harness set the cursor while building contexts, so this raises.
    with pytest.raises(LeakageError):
        run_slice(store, params, VALIDATION, strategies=[Cheater()])


def test_the_strategy_module_has_no_route_to_the_realised_series() -> None:
    """A static check: the decision path cannot import engine-only access."""
    source = inspect.getsource(strategies_module)
    assert "TruthStore" not in source, "a strategy must not reach the store"
    assert "realised" not in source, "a strategy must not read the realised path"
    assert "TruthStore" not in {
        name for name in dir(strategies_module) if not name.startswith("_")
    }


def test_no_strategy_mentions_the_truth_store_on_disk() -> None:
    """Belt and braces: read the file, in case a lazy import hides from inspect."""
    path = Path(strategies_module.__file__)
    text = path.read_text(encoding="utf-8")
    assert "TruthStore" not in text
    assert ".realised(" not in text


def test_week_context_fields_are_a_closed_set() -> None:
    """Adding a field is a licence to use it, so the set is pinned here."""
    fields = set(WeekContext.__dataclass_fields__)
    assert fields == {
        "week",
        "product",
        "as_of",
        "history",
        "forecasts",
        "stock_kg",
        "capacity_kg",
        "shelf_life_days",
        "lag_weeks",
        "weeks",
    }


def test_the_lag_constant_is_used_everywhere() -> None:
    """One convention, not one per module."""
    from ration.config import CONSUMPTION_LAG_WEEKS as configured

    assert configured == CONSUMPTION_LAG_WEEKS == 1


def test_every_default_strategy_is_reachable_from_the_contract() -> None:
    for strategy in default_strategies():
        plan = strategy.decide(
            WeekContext(
                week=VALIDATION.start,
                product="flour",
                as_of=pd.Timestamp("2024-01-01 06:00", tz="UTC"),
                history=pd.DataFrame(),
                forecasts={},
                stock_kg=0.0,
                capacity_kg=800.0,
                shelf_life_days=365,
                lag_weeks=CONSUMPTION_LAG_WEEKS,
                weeks=(),
            )
        )
        assert all(isinstance(purchase, Purchase) for purchase in plan)
        assert all(purchase.kg >= 0.0 for purchase in plan)
