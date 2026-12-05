# Data contract for the agent round

The agent round (`src/ration/agents/round2/`) reads data only through the `DataProvider` protocol
in `src/ration/agents/round2/data.py`.

```bash
make agents                           # real data, forecasts stored by the latest round 1
make agents RUN_ID=<round-1 run id>   # real data, forecasts of that round-1 run
make agents-live                      # real data, Timestral called live, next Monday
make agents-live AS_OF=2026-12-07     # real data, chosen decision date
make agents-fixture AS_OF=2021-12-13  # SYNTHETIC fixture bakery, offline data
make agents-live AS_OF=2026-12-07 PROVIDER=pkg.module:Class   # any other DataProvider
```

With round 1's forecasts (`make agents`), the provider is `RealBakeryProvider`
(`src/ration/agents/round2/round1_provider.py`) and Timestral is not called again.

**Live forecasts: `BakeryProvider`** (`src/ration/agents/round2/bakery_provider.py`), the live
ClickHouse tables read through `BakeryData`, pinned to the decision instant:

| Dataset | Source | Status shown to the agents and on screen |
|---|---|---|
| sales | `sales_app_daily`, weekly per product group (`bakery.ARTICLE_GROUPS` + `other`), complete weeks only | real to 2022-09-30, SIMULATED after: the label gives the simulated share of the last 52 visible weeks |
| usage | sales x `bakery.RECIPES` (the round-1 `ingredient_kg` series) | ASSUMPTION |
| price | butter and eggs (Rungis wholesale), milk (retail), sugar (monthly average), EUR/kg | real. **No flour price**: only an index that stops in 2025-01 |
| stock | `stock_levels` when entered by hand (dashboard), else `bakery.INITIAL_STOCK_KG` | FICTIONAL until entered |
| storage | `bakery.STORAGE_CAPACITY_KG` summed per zone (dry: flour, sugar; cold: butter, eggs, milk) | FICTIONAL |
| finance | cash 12,000 EUR, weekly budget 2,500 EUR, carrying cost 8 %/year (METHODOLOGY) | FICTIONAL |
| staff | `bakery.STAFF_ROSTER` | FICTIONAL |

`FixtureBakeryProvider` (SYNTHETIC, `src/ration/agents/round2/fixture.py`) remains as an offline
example of every method below and feeds the unit tests.

## Rule #1: `issued_at`

Every row carries `issued_at`, the UTC instant the value became known. The agents only see
rows with `issued_at <= decision instant`; snapshots dated later raise `LeakageError`.

- Weekly sales/usage: known at the end of the week at the earliest. The fixture uses the
  Monday after the week, 06:00 UTC.
- Prices: the publication time of the quote (RNM, Metro).
- `issued_at` must be timezone-aware (`datetime64[ns, UTC]`), otherwise the frame is refused.

## Metadata

| Method | Returns |
|---|---|
| `provenance()` | `{"sales": "real: Kaggle French Bakery ...", "price": "real: RNM ...", "stock": "FICTIONAL ...", ...}`. A value that does not start with `real` is shown as synthetic or fictional everywhere. |
| `products()` | `list[Product(name, label, production_minutes_per_unit)]` |
| `ingredients()` | `list[Ingredient(name, label, unit "kg"/"l"/"unit", shelf_life_days, storage_zone "dry"/"cold"/"frozen", kg_per_unit, suppliers)]` |

## Weekly history (one row per item and week, `week_start` = Monday)

| Method | Columns |
|---|---|
| `sales_history()` | `product, week_start, issued_at, units` |
| `usage_history()` | `ingredient, week_start, issued_at, quantity` (in the ingredient's unit) |
| `price_history()` | `ingredient, week_start, issued_at, price_eur` (+ optional `source`) |

Usage can come from the recipes x sales, or from purchase records. The agents don't care
how it is built, only that it is honest about `issued_at`.

## Snapshots at the decision instant

| Method | Returns |
|---|---|
| `stock(as_of)` | `list[StockLevel(ingredient, quantity, issued_at, oldest_lot_age_days, is_fictional=True)]` |
| `storage_capacity(as_of)` | `Snapshot(issued_at, {"dry": kg, "cold": kg, "frozen": kg})` |
| `finance(as_of)` | `Snapshot(issued_at, {"cash_available_eur", "weekly_purchase_budget_eur", "carrying_cost_pct_per_week"})` |
| `staff(as_of)` | `Snapshot(issued_at, {"weekly_production_hours", "absence_hours": {"YYYY-MM-DD": h}, "extra_hourly_cost_eur", "hiring_lead_time_weeks"})` |

Stock is entered by hand at first (CLAUDE.md), so `is_fictional` stays `True` until it is real.
