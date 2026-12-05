"""Real-data provider of the agent round: anti-leakage first, then labels and coverage.

Offline: the ClickHouse tables are replaced by the fake frames of conftest, whose rows
published after the decision instant carry absurd values on purpose.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from conftest import build_fake_tables, make_fake_query
from ration import bakery
from ration.agents.round2.bakery_provider import OTHER, BakeryProvider, product_articles
from ration.agents.round2.data import VisibleData
from ration.agents.round2.pipeline import run_round
from ration.agents.round2.store import save_json
from ration.agents.store import current_stock_levels, write_stock_levels
from test_agents_round import ScriptedLLM, _rec, full_script, naive

HISTORIES = ("sales_history", "usage_history", "price_history")


@pytest.fixture
def provider(as_of, fake_query):
    return BakeryProvider(as_of, query=fake_query)


# -- anti-leakage ---------------------------------------------------------------------------
def test_no_row_is_issued_after_the_decision_instant(provider, as_of):
    for name in HISTORIES:
        frame = getattr(provider, name)()
        assert not frame.empty, name
        assert frame["issued_at"].dt.tz is not None, name
        assert (frame["issued_at"] <= as_of).all(), name


def test_future_values_never_reach_the_agents(provider):
    # Future rows of the fake tables: units x 1,000,000, butter 999, eggs 99999 per 100.
    assert provider.sales_history()["units"].max() < 100_000
    assert provider.usage_history()["quantity"].max() < 100_000
    prices = provider.price_history()
    assert prices["price_eur"].max() < 50
    assert prices.loc[prices["ingredient"] == "butter", "price_eur"].max() <= 7.0


def test_weekly_rows_are_stamped_after_their_week_and_their_quote(provider):
    for name in HISTORIES:
        frame = getattr(provider, name)()
        week_end = pd.to_datetime(frame["week_start"]).dt.tz_localize("UTC") + pd.Timedelta(days=7)
        assert (frame["issued_at"] >= week_end).all(), name


def test_an_earlier_decision_only_sees_what_was_known_then(as_of, fake_query):
    """Pinned late, read early: every row served is a row the early provider also has."""
    early = as_of - pd.Timedelta(weeks=4)
    late_view = VisibleData(BakeryProvider(as_of, query=fake_query), early)
    early_view = VisibleData(BakeryProvider(early, query=fake_query), early)
    for kind in ("sales", "usage", "price"):
        seen = late_view.history(kind)
        truth = early_view.history(kind).set_index(["item", "week_start"])["value"]
        assert not seen.empty
        assert (seen["issued_at"] <= early).all()
        for row in seen.itertuples():
            assert truth[(row.item, row.week_start)] == pytest.approx(row.value), kind
    assert late_view.watermark <= early


def test_series_share_the_same_last_complete_week(provider):
    last = {name: getattr(provider, name)()["week_start"].max() for name in HISTORIES}
    assert len({pd.Timestamp(v) for v in last.values()}) == 1
    assert pd.Timestamp(last["sales_history"]) == pd.Timestamp("2026-03-02")  # 03-09 incomplete


def test_stock_entered_after_the_decision_is_ignored(as_of):
    tables = build_fake_tables()
    tables["stock_levels"] = pd.DataFrame(
        [
            ("butter", 42.0, as_of - pd.Timedelta(days=1), 0, "entered by hand"),
            ("butter", 9999.0, as_of + pd.Timedelta(days=1), 0, "entered by hand"),
        ],
        columns=["ingredient", "kg", "issued_at", "is_fictional", "source"],
    )
    provider = BakeryProvider(as_of, query=make_fake_query(tables))
    stock = {s.ingredient: s for s in VisibleData(provider, as_of).stock()}
    assert stock["butter"].quantity == 42.0 and not stock["butter"].is_fictional
    assert stock["flour"].is_fictional  # never entered: fictional default, labelled
    assert provider.provenance()["stock"].startswith("PARTLY FICTIONAL")


# -- labels and coverage --------------------------------------------------------------------
def test_provenance_says_what_is_not_real(provider):
    prov = provider.provenance()
    assert prov["price"].startswith("real")
    assert prov["sales"].startswith("SIMULATED for 100%")  # the fake data is simulated from 2025
    for key in ("usage", "stock", "storage", "finance", "staff"):
        assert not prov[key].lower().startswith("real"), key


def test_products_cover_every_recipe_article_once():
    groups = product_articles()
    flat = [a for arts in groups.values() for a in arts]
    assert sorted(flat) == sorted(bakery.RECIPES)
    assert groups[OTHER] and "TRADITIONAL BAGUETTE" not in groups[OTHER]


def test_bake_minutes_follow_what_the_group_sold(provider):
    minutes = {p.name: p.production_minutes_per_unit for p in provider.products()}
    # Only TRADITIONAL BAGUETTE and CROISSANT are sold in the fake data.
    assert minutes["baguettes"] == bakery.BAKE_MINUTES["TRADITIONAL BAGUETTE"]
    assert minutes["viennoiseries"] == bakery.BAKE_MINUTES["CROISSANT"]


def test_flour_has_no_price_series(provider):
    priced = set(provider.price_history()["ingredient"])
    assert priced == {"butter", "eggs", "milk", "sugar"}  # flour is an index, and stale


def test_zones_sum_the_fictional_capacities(provider, as_of):
    zones = provider.storage_capacity(as_of).values
    assert sum(zones.values()) == sum(bakery.STORAGE_CAPACITY_KG.values())
    assert {i.storage_zone for i in provider.ingredients()} == set(zones)


# -- the round on this provider -------------------------------------------------------------
def test_round_runs_on_the_bakery_tables(provider, as_of, tmp_path):
    plan = {
        "decision": "ACT",
        "summary": "Buy butter before galette_season and christmas.",
        "recommendations": [_rec("butter", 60.0, related_event="galette_season")],
        "rejected_alternatives": [{"option": "wait", "reason": "price"}],
    }
    llm = ScriptedLLM(full_script({"storage": "ACT"}, plan))
    result = run_round(provider, as_of, llm, forecaster=naive, trace=False, run_id="real1")
    payload = json.loads(save_json(result, tmp_path).read_text())

    assert list(result.forecasts.errors) == ["price:flour"]  # an index, not a price
    assert len(payload["forecasts"]["series"]) == 7 + 5 + 4  # products, usage, prices
    assert all(s["issued_at"] == as_of.isoformat() for s in payload["forecasts"]["series"])
    assert payload["plan"]["status"] == "PENDING_HUMAN"
    assert {i["name"] for i in payload["catalog"]["ingredients"]} == set(bakery.INGREDIENTS)
    assert all(s["is_fictional"] for s in payload["catalog"]["stock"])
    assert "error" in payload["facts"]["ingredients"]["flour"]["price_trend"]  # no flour price


# -- stock entered by hand ------------------------------------------------------------------
def test_write_stock_levels_appends_real_counts():
    written = []
    n = write_stock_levels(
        {"butter": 55.5, "flour": 640.0}, insert=lambda t, df: written.append((t, df))
    )
    table, df = written[0]
    assert n == 2 and table == "stock_levels"
    assert set(df["is_fictional"]) == {0}
    assert df["issued_at"].iloc[0].tzinfo is not None
    assert dict(zip(df["ingredient"], df["kg"], strict=True)) == {"butter": 55.5, "flour": 640.0}


@pytest.mark.parametrize("bad", [{"caviar": 1.0}, {"butter": -1.0}, {"butter": float("nan")}])
def test_write_stock_levels_refuses_bad_input(bad):
    with pytest.raises(ValueError):
        write_stock_levels(bad, insert=lambda t, df: pytest.fail("must not insert"))


def test_current_stock_is_fictional_until_entered(fake_query, as_of):
    levels = current_stock_levels(as_of, query=fake_query)
    assert set(levels) == set(bakery.INGREDIENTS)
    assert all(v["is_fictional"] for v in levels.values())
