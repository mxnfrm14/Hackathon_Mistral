import pandas as pd
import pytest

from ration import bakery
from ration.agents.data import (
    BakeryData,
    default_as_of,
    parse_eggs,
    parse_sugar,
)

ARTICLES = ("CROISSANT", "TRADITIONAL BAGUETTE")


def test_daily_sales_drops_rows_after_as_of(fake_bakery_data, fake_tables, as_of):
    raw = fake_tables["sales_app_daily"]
    assert (
        pd.to_datetime(raw["issued_at"]).dt.tz_localize("UTC") > as_of
    ).any()  # fixture has future
    df = fake_bakery_data.daily_sales(ARTICLES)
    assert not df.empty
    assert (df["issued_at"] <= as_of).all()
    assert df["units"].max() < 1_000_000
    assert set(df["article"]) == set(ARTICLES)
    assert list(df.columns) == [
        "sale_date",
        "article",
        "units",
        "is_open",
        "origin",
        "event",
        "issued_at",
    ]


def test_weekly_units_only_complete_weeks(fake_bakery_data, as_of):
    w = fake_bakery_data.weekly_units(ARTICLES)
    assert as_of.weekday() == 2  # Wednesday
    assert w["week_start"].max() == pd.Timestamp("2026-03-02")  # week of 03-09 is incomplete
    assert w["units"].max() < 1_000_000
    last = w.iloc[-1]
    assert last["units"] == 7 * 300
    assert last["simulated_share"] == 1.0


def test_weekly_units_keeps_gaps_as_nan(fake_bakery_data):
    w = fake_bakery_data.weekly_units(ARTICLES).set_index("week_start")
    assert pd.isna(w.loc[pd.Timestamp("2025-09-01"), "units"])  # no row at all
    assert w.loc[pd.Timestamp("2025-08-04"), "units"] == 0  # closed week is a known zero
    assert len(w) == len(pd.date_range(w.index.min(), w.index.max(), freq="7D"))


def test_weekly_units_has_enough_history_for_event_uplift(fake_bakery_data):
    w = fake_bakery_data.weekly_units(("GALETTE 8 PERS",))
    assert len(w) > 104
    assert w["units"].max() > 0


def test_weekly_prices_respects_publication_lag(fake_bakery_data, as_of):
    p = fake_bakery_data.weekly_prices("butter")
    assert list(p.columns) == ["week_start", "price_eur_per_kg", "observed_on"]
    assert p["observed_on"].max() == pd.Timestamp("2026-03-03")  # 8 days before: in
    assert (p["observed_on"] != pd.Timestamp("2026-03-08")).all()  # 3 days before: out
    assert p["price_eur_per_kg"].iloc[-1] == 7.0
    assert p["price_eur_per_kg"].max() < 999
    assert p["week_start"].max() == pd.Timestamp("2026-03-02")


@pytest.mark.parametrize("ing,expected", [("eggs", 15 / 6), ("milk", 1.0), ("sugar", 0.5)])
def test_other_prices_no_leakage_and_units(fake_bakery_data, ing, expected):
    p = fake_bakery_data.weekly_prices(ing)
    assert p["price_eur_per_kg"].iloc[-1] == pytest.approx(expected)
    assert p["price_eur_per_kg"].max() < 100
    assert fake_bakery_data.price_unit(ing) == "EUR/kg"


def test_flour_is_an_index(fake_bakery_data):
    p = fake_bakery_data.weekly_prices("flour")
    assert fake_bakery_data.price_unit("flour") == "index"
    assert p["price_eur_per_kg"].iloc[-1] == pytest.approx(125.3)
    assert p["week_start"].max() > pd.Timestamp("2025-01-31")  # carried forward (stale)


def test_parse_eggs_converts_to_eur_per_kg():
    raw = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-05")],
            "product": ["Oeuf"],
            "seller": ["Grossistes"],
            "market": ["MIN de Rungis : Suf"],
            "unir": ["euro HT les 100 pièces".encode("latin-1").hex()],
            "pricing": ["30"],
        }
    )
    out = parse_eggs(raw)
    assert out["price_eur_per_kg"].iloc[0] == pytest.approx(5.0)


def test_parse_sugar_skips_header_row():
    raw = pd.DataFrame(
        {"c1": ["date", "2026-09", "2026-10"], "c2": ["average_eur_per_ton", "497", "495"]}
    )
    out = parse_sugar(raw)
    assert len(out) == 2
    assert out["price_eur_per_kg"].tolist() == pytest.approx([0.497, 0.495])
    assert out["observed_on"].iloc[0] == pd.Timestamp("2026-09-30")


def test_stock_levels_fallback_is_fictional(fake_bakery_data):
    s = fake_bakery_data.stock_levels()
    assert set(s) == set(bakery.INGREDIENTS)
    for ing, row in s.items():
        assert row["is_fictional"] is True
        assert row["source"] == "ration.bakery.INITIAL_STOCK_KG"
        assert row["kg"] == bakery.INITIAL_STOCK_KG[ing]


def test_stock_levels_latest_known_wins(fake_tables, fake_query, as_of):
    fake_tables["stock_levels"] = pd.DataFrame(
        {
            "ingredient": ["flour", "flour", "flour"],
            "kg": [10.0, 20.0, 9999.0],
            "issued_at": pd.to_datetime(["2026-03-01", "2026-03-05", "2026-03-20"]),
            "is_fictional": [0, 0, 0],
            "source": ["manual"] * 3,
        }
    )
    row = BakeryData(as_of, query=fake_query).stock_levels()["flour"]
    assert row["kg"] == 20.0 and row["is_fictional"] is False


def test_naive_as_of_rejected(fake_query):
    with pytest.raises(ValueError):
        BakeryData(pd.Timestamp("2026-03-11 06:00"), query=fake_query)


def test_unknown_ingredient(fake_bakery_data):
    with pytest.raises(KeyError):
        fake_bakery_data.weekly_prices("caviar")


def test_default_as_of_is_monday_after_last_sale(fake_query):
    t = default_as_of(fake_query)
    assert t.tzinfo is not None and t.weekday() == 0 and t.hour == 6
    assert t == pd.Timestamp("2026-07-06 06:00", tz="UTC")  # last fixture sale 2026-06-30 (Tue)


def test_weekly_units_no_complete_week_returns_empty_frame(as_of):
    rows = [
        (pd.Timestamp("2026-03-02") + pd.Timedelta(days=i), "CROISSANT", 5, 1, "real", "")
        + (pd.Timestamp("2026-03-03") + pd.Timedelta(days=i),)
        for i in range(3)
    ]
    sales = pd.DataFrame(
        rows, columns=["sale_date", "article", "units", "is_open", "origin", "event", "issued_at"]
    )
    data = BakeryData(as_of, query=lambda sql, params=None: sales.copy())
    w = data.weekly_units(("CROISSANT",))
    assert w.empty
    assert list(w.columns) == ["week_start", "units", "simulated_share"]
