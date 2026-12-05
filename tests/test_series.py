from __future__ import annotations

import pandas as pd
import pytest

from conftest import build_fake_tables, make_fake_query
from ration import bakery
from ration.agents.data import BakeryData
from ration.agents.series import (
    KINDS,
    Series,
    build_series,
    catalog,
    is_stale,
    series_key,
    validate_request,
)

SALES_COLS = ["sale_date", "article", "units", "is_open", "origin", "event", "issued_at"]


def _data_with_sales(as_of, rows, tables=None):
    tables = dict(tables or build_fake_tables(as_of))
    tables["sales_app_daily"] = pd.DataFrame(rows, columns=SALES_COLS)
    return BakeryData(as_of, query=make_fake_query(tables))


def _week_rows(monday, per_day: dict[str, int]):
    rows = []
    for i in range(7):
        d = pd.Timestamp(monday) + pd.Timedelta(days=i)
        for article, units in per_day.items():
            rows.append((d, article, units, 1, "real", "", d + pd.Timedelta(days=1)))
    return rows


def test_series_key_and_kinds():
    assert KINDS == ("article_units", "ingredient_kg", "ingredient_price", "bake_hours")
    assert series_key("ingredient_kg", "butter") == "ingredient_kg:butter"


def test_ingredient_kg_uses_recipes(as_of):
    rows = _week_rows("2026-03-02", {"CROISSANT": 0}) + []
    rows[0] = (
        pd.Timestamp("2026-03-02"),
        "CROISSANT",
        10,
        1,
        "real",
        "",
        pd.Timestamp("2026-03-03"),
    )
    data = _data_with_sales(as_of, rows)
    s = build_series(data, "ingredient_kg", "butter")
    assert s.unit == "kg"
    assert s.is_assumption_based is True
    assert s.values[-1] == pytest.approx(10 * bakery.RECIPES["CROISSANT"]["butter"] / 1000)
    assert s.weeks[-1].isoformat() == "2026-03-02"


def test_bake_hours(as_of):
    rows = _week_rows("2026-03-02", {"CROISSANT": 0})
    rows[0] = (
        pd.Timestamp("2026-03-02"),
        "CROISSANT",
        30,
        1,
        "real",
        "",
        pd.Timestamp("2026-03-03"),
    )
    data = _data_with_sales(as_of, rows)
    s = build_series(data, "bake_hours", "all")
    assert s.unit == "hours"
    assert s.is_assumption_based is True
    assert s.values[-1] == pytest.approx(30 * bakery.BAKE_MINUTES["CROISSANT"] / 60)


def test_gaps_are_none_not_zeros(fake_bakery_data):
    for kind, target in (
        ("article_units", "CROISSANT"),
        ("ingredient_kg", "butter"),
        ("bake_hours", "all"),
    ):
        s = build_series(fake_bakery_data, kind, target)
        by_week = dict(zip(s.weeks, s.values, strict=True))
        assert by_week[pd.Timestamp("2025-09-01").date()] is None  # no row at all
        assert by_week[pd.Timestamp("2025-08-04").date()] == 0  # closed week: known zero
        assert len(s.weeks) == len(s.values)


def test_unmapped_share_reported(as_of):
    rows = _week_rows("2026-03-02", {"CROISSANT": 30, "MYSTERY ITEM": 10})
    data = _data_with_sales(as_of, rows)
    s = build_series(data, "ingredient_kg", "butter")
    assert s.unmapped_unit_share == pytest.approx(0.25)
    mapped = build_series(data, "article_units", "CROISSANT")
    assert mapped.unmapped_unit_share == 0.0


def test_article_units_group_and_simulated_share(fake_bakery_data):
    s = build_series(fake_bakery_data, "article_units", "galettes")
    assert s.unit == "units"
    assert s.is_assumption_based is False
    assert s.simulated_share > 0
    assert s.last_known_week == pd.Timestamp("2026-03-02").date()


def test_history_weeks_limits_window(fake_bakery_data):
    s = build_series(fake_bakery_data, "article_units", "CROISSANT", history_weeks=10)
    assert len(s.weeks) == 10


def test_price_series_units(fake_bakery_data):
    assert build_series(fake_bakery_data, "ingredient_price", "butter").unit == "EUR/kg"
    assert build_series(fake_bakery_data, "ingredient_price", "flour").unit == "index"


def test_stale_price_series_detected(as_of):
    tables = build_fake_tables(as_of)
    cutoff = as_of - pd.Timedelta(weeks=20)
    tables["butter_pricing"] = tables["butter_pricing"][
        pd.to_datetime(tables["butter_pricing"]["date"]) <= cutoff.tz_localize(None)
    ]
    data = BakeryData(as_of, query=make_fake_query(tables))
    s = build_series(data, "ingredient_price", "butter")
    assert is_stale(s, as_of) is True
    fresh = build_series(
        BakeryData(as_of, query=make_fake_query(build_fake_tables(as_of))),
        "ingredient_price",
        "butter",
    )
    assert is_stale(fresh, as_of) is False


def test_empty_series_is_stale(as_of):
    s = Series("k:t", "k", "t", "u", [], [], False, 0.0, 0.0)
    assert s.last_known_week is None
    assert is_stale(s, as_of) is True


def test_validate_request_rejects_unknown_target_listing_choices():
    validate_request("article_units", "galettes")
    validate_request("article_units", "CROISSANT")
    validate_request("ingredient_kg", "butter")
    validate_request("bake_hours", "all")
    with pytest.raises(ValueError, match="butter"):
        validate_request("ingredient_kg", "butterr")
    with pytest.raises(ValueError, match="galettes"):
        validate_request("article_units", "nope")
    with pytest.raises(ValueError, match="bake_hours"):
        validate_request("bake-hours", "all")
    with pytest.raises(ValueError, match="all"):
        validate_request("bake_hours", "x")


def test_build_series_rejects_invalid_request(fake_bakery_data):
    with pytest.raises(ValueError):
        build_series(fake_bakery_data, "ingredient_kg", "unobtainium")


def test_builder_never_uses_future_rows(fake_bakery_data, as_of):
    for kind, target in (
        ("article_units", "galettes"),
        ("article_units", "GALETTE 8 PERS"),
        ("ingredient_kg", "flour"),
        ("ingredient_kg", "butter"),
        ("bake_hours", "all"),
        ("ingredient_price", "butter"),
        ("ingredient_price", "eggs"),
        ("ingredient_price", "sugar"),
    ):
        s = build_series(fake_bakery_data, kind, target)
        vals = [v for v in s.values if v is not None]
        assert vals and max(vals) < 100_000, (kind, target)
        assert s.weeks[-1] <= (as_of - pd.Timedelta(days=7)).date()


def test_catalog(fake_bakery_data):
    cat = catalog(fake_bakery_data)
    assert [c["kind"] for c in cat] == list(KINDS)
    by = {c["kind"]: c for c in cat}
    assert "galettes" in by["article_units"]["targets"]
    assert by["ingredient_kg"]["targets"] == list(bakery.INGREDIENTS)
    assert by["bake_hours"]["targets"] == ["all"]
    assert by["ingredient_price"]["unit"] == "EUR/kg"
    assert set(by["ingredient_price"]["last_known_week"]) == set(bakery.INGREDIENTS)
