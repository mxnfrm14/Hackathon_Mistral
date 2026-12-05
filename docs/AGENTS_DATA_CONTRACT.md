# Data contract for the agent round

The agent round (`src/ration/agents/round2/`) reads data only through the `DataProvider` protocol
in `src/ration/agents/round2/data.py`. Implement that class, and the agents run on real data:

```bash
make agents AS_OF=2021-12-13 PROVIDER=ration.data.bakery:BakeryProvider
```

Until then, `FixtureBakeryProvider` (SYNTHETIC, `src/ration/agents/round2/fixture.py`) is used. It
is a working example of every method below.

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
