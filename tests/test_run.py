"""The harness: slice boundaries, the blind guard, and the forward pass."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ration.backtest.run import (
    BLIND_ENV_VAR,
    Slice,
    _build_contexts,
    default_clients,
    make_slices,
    placebo_distribution,
    run_blind_test,
    run_slice,
    run_validation,
)
from ration.backtest.strategies import (
    Purchase,
    WeekContext,
    default_strategies,
)
from ration.backtest.truth import TruthStore
from ration.config import CONSUMPTION_LAG_WEEKS
from ration.synth.generate_market import GeneratorParams

PRODUCTS = ("strawberries", "leeks", "flour")
VALIDATION = Slice("validation", 104, 130)


def test_slices_are_train_validation_blind() -> None:
    slices = make_slices(156)
    assert (slices["train"].start, slices["train"].stop) == (0, 104)
    assert (slices["validation"].start, slices["validation"].stop) == (104, 130)
    assert (slices["blind"].start, slices["blind"].stop) == (130, 156)
    assert slices["validation"].n_weeks == 26
    assert slices["blind"].n_weeks == 26


def test_slices_do_not_overlap_and_leave_no_gap() -> None:
    slices = make_slices(156)
    ordered = [slices["train"], slices["validation"], slices["blind"]]
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        assert earlier.stop == later.start


def test_too_short_a_history_is_refused() -> None:
    with pytest.raises(ValueError, match="need at least"):
        make_slices(100)


def test_slice_rejects_an_inverted_window() -> None:
    with pytest.raises(ValueError, match="stop must be > start"):
        Slice("broken", 10, 10)
    with pytest.raises(ValueError, match="start must be >= 0"):
        Slice("broken", -1, 10)


def test_blind_test_is_sealed_without_the_env_var(
    market: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(BLIND_ENV_VAR, raising=False)
    with pytest.raises(PermissionError, match="sealed"):
        run_blind_test(market)


def test_blind_test_rejects_any_other_value(
    market: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BLIND_ENV_VAR, "true")
    with pytest.raises(PermissionError, match="sealed"):
        run_blind_test(market)


def test_default_clients_cover_both_variables(market: pd.DataFrame) -> None:
    clients = default_clients(market)
    assert set(clients) == {"demand_kg", "purchase_price_eur"}
    # Both are the seasonal baseline, so a price forecast can actually move.
    assert {client.name for client in clients.values()} == {"seasonal_naive"}


def test_contexts_start_lag_weeks_before_the_window(
    store: TruthStore, params: GeneratorParams, market: pd.DataFrame
) -> None:
    contexts = _build_contexts(store, params, VALIDATION, 8, default_clients(market))
    for product, product_contexts in contexts.items():
        weeks = [ctx.week for ctx in product_contexts]
        assert weeks == sorted(weeks)
        assert weeks[0] == VALIDATION.start - CONSUMPTION_LAG_WEEKS, (
            f"{product}: the first decision must stock the window's first week"
        )
        assert weeks[-1] == VALIDATION.stop - 1


def test_every_context_carries_a_closed_set_of_fields(
    store: TruthStore, params: GeneratorParams, market: pd.DataFrame
) -> None:
    contexts = _build_contexts(store, params, VALIDATION, 8, default_clients(market))
    context = contexts["flour"][0]

    assert isinstance(context, WeekContext)
    assert context.stock_kg == 0.0, "filled by the forward pass, not at build time"
    assert context.shelf_life_days == 365
    assert context.lag_weeks == CONSUMPTION_LAG_WEEKS
    assert set(context.forecasts) == {"demand_kg", "purchase_price_eur"}


def test_run_validation_produces_every_strategy(market: pd.DataFrame) -> None:
    report = run_validation(market)

    assert set(report.strategies) == {
        "buy_as_needed",
        "seasonal_naive",
        "always_early",
        "pipeline",
        "placebo",
    }
    assert report.slice == VALIDATION
    for name, strategy_report in report.strategies.items():
        assert len(strategy_report.totals) == 4, f"{name}: 3 products plus 'all'"
        assert set(strategy_report.totals["product"]) == {*PRODUCTS, "all"}
        assert strategy_report.weekly["week"].min() == VALIDATION.start
        assert strategy_report.weekly["week"].max() == VALIDATION.stop - 1


def test_weekly_cost_adds_up_to_the_headline_total(market: pd.DataFrame) -> None:
    report = run_validation(market)
    for name, strategy_report in report.strategies.items():
        for product in PRODUCTS:
            weekly = strategy_report.weekly.loc[
                strategy_report.weekly["product"] == product, "cost_eur"
            ].sum()
            total = strategy_report.totals.loc[
                strategy_report.totals["product"] == product, "cost_eur"
            ].iloc[0]
            assert weekly == pytest.approx(total), f"{name}/{product}"


def test_stock_is_live_during_the_forward_pass(market: pd.DataFrame) -> None:
    """A strategy must see the stock its own earlier orders left behind."""
    seen: list[float] = []

    class Spy:
        name = "spy"

        def decide(self, ctx: WeekContext) -> list[Purchase]:
            seen.append(ctx.stock_kg)
            return []

    store = TruthStore(market)
    params = GeneratorParams()
    contexts = _build_contexts(store, params, VALIDATION, 8, default_clients(market))
    assert len(contexts["flour"]) == VALIDATION.n_weeks + CONSUMPTION_LAG_WEEKS

    run_slice(store, params, VALIDATION, strategies=[Spy()])

    assert len(seen) == len(PRODUCTS) * len(contexts["flour"])
    # An empty plan leaves the shelf empty, so every observation is zero.
    assert all(value == 0.0 for value in seen)


def test_stock_grows_when_a_strategy_actually_buys(market: pd.DataFrame) -> None:
    """Flour has a year of shelf life, so stock should visibly accumulate."""
    seen: list[float] = []

    class Hoarder:
        name = "hoarder"

        def decide(self, ctx: WeekContext) -> list[Purchase]:
            seen.append(ctx.stock_kg)
            return [Purchase(week=ctx.week, kg=200.0)]

    store = TruthStore(market)
    params = GeneratorParams()
    run_slice(store, params, VALIDATION, strategies=[Hoarder()])

    assert max(seen) > 0.0, "the engine must report the stock it is holding"
    # The shelf is capped at 800 kg, so the reported stock must stay under it.
    assert max(seen) <= params.product("flour").capacity_kg


def test_pipeline_differs_from_the_baseline_but_keeps_its_volume(
    market: pd.DataFrame,
) -> None:
    report = run_validation(market)
    pipeline = report.strategies["pipeline"]
    baseline = report.strategies["buy_as_needed"]

    # Flour is the only product whose shelf life allows buying early.
    assert pipeline.purchases["flour"] != baseline.purchases["flour"]

    for product in PRODUCTS:
        pipeline_kg = sum(pipeline.purchases[product].values())
        baseline_kg = sum(baseline.purchases[product].values())
        # The credit ledger returns early volume later, so totals track closely.
        assert pipeline_kg == pytest.approx(baseline_kg, rel=0.10), product


def test_placebo_is_reproducible_across_runs(market: pd.DataFrame) -> None:
    first = run_validation(market).strategies["placebo"]
    second = run_validation(market).strategies["placebo"]
    assert first.totals["cost_eur"].tolist() == second.totals["cost_eur"].tolist()


def test_fill_and_waste_rates_are_within_zero_and_one(market: pd.DataFrame) -> None:
    report = run_validation(market)
    for strategy_report in report.strategies.values():
        totals = strategy_report.totals
        assert ((totals["fill_rate"] >= 0) & (totals["fill_rate"] <= 1.0)).all()
        assert ((totals["waste_rate"] >= 0) & (totals["waste_rate"] <= 1.0)).all()
        assert (totals["cost_per_kg_eur"] > 0).all()


def test_a_strategy_that_orders_in_the_past_is_refused(market: pd.DataFrame) -> None:
    class TimeTraveller:
        name = "time_traveller"

        def decide(self, ctx: WeekContext) -> list[Purchase]:
            return [Purchase(week=max(0, ctx.week - 1), kg=1.0)]

    store = TruthStore(market)
    params = GeneratorParams()
    with pytest.raises(ValueError, match="cannot be placed in the past"):
        run_slice(store, params, VALIDATION, strategies=[TimeTraveller()])


def test_a_strategy_returning_something_else_is_refused(
    market: pd.DataFrame,
) -> None:
    class Sloppy:
        name = "sloppy"

        def decide(self, ctx: WeekContext) -> list[int]:
            return [1]

    store = TruthStore(market)
    params = GeneratorParams()
    with pytest.raises(TypeError, match="must return Purchase objects"):
        run_slice(store, params, VALIDATION, strategies=[Sloppy()])


def test_placebo_distribution_is_reproducible_and_positive(
    market: pd.DataFrame,
) -> None:
    store = TruthStore(market)
    draws = placebo_distribution(
        store, GeneratorParams(), VALIDATION, default_clients(market), draws=3
    )
    assert draws.shape == (3,)
    assert np.isfinite(draws).all()
    assert (draws > 0).all()


def test_run_slice_defaults_to_the_five_strategies(market: pd.DataFrame) -> None:
    store = TruthStore(market)
    report = run_slice(store, GeneratorParams(), VALIDATION)
    assert set(report.strategies) == {s.name for s in default_strategies()}
