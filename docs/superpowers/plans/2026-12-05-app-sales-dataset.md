# App Sales Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `sales_app_daily`, one complete daily per-article sales history for one French bakery, 2021-01-02 → 2026-12-04, real where it exists and simulated elsewhere, with event products every year.

**Architecture:** One pure-pandas module `ration.synth.app_sales` turns the real ticket lines into a real daily base, fills the missing days by analog-day replay, adds an event-product layer from the `ration.events` calendar, and reloads ClickHouse through `ration.ingest._common.reload_table`. Every function except `load()` is offline and tested on small frames.

**Tech Stack:** Python 3.14, pandas, numpy (`default_rng(SEED)`), clickhouse-connect via `ration.db`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-app-sales-dataset-design.md`

## Global Constraints

- Span: `REAL_START = 2021-01-02`, `REAL_END = 2022-09-30`, `SIM_END = 2026-12-04` (inclusive).
- `origin` ∈ {`real`, `simulated`}; `source` = `kaggle:matthieugimbert/french-bakery-daily-sales` for real rows, `simulated:analog-replay` for the simulated base, `simulated:event-layer` for event rows.
- `issued_at` = local Europe/Paris midnight ending `sale_date`, naive UTC (`ration.ingest._common.day_end_utc`).
- Reproducible: `SEED = 42` from `ration.config`; same seed → identical frame.
- Junk articles dropped: `.`, `ARTICLE 295`.
- Price inflation for simulated days, applied on 1 Jan of each year on top of the latest real price: 2023 +8 %, 2024 +3 %, 2025 +2 %, 2026 +1.5 % (2022 +6 % is already in the real 2022 prices, so not applied again).
- Holiday-eve uplift (from ddop): ×1.24 on the day before Easter Monday, Ascension, Whit Monday, in simulated days only.
- Code, identifiers, comments in English; article names in French upper case.

## Review Focus

- A simulated day whose analog is a closed real day: the target must be closed (no rows, `is_open = 0` marker row), not zero-unit rows for every article. → Task 2 test `test_closed_analog_gives_closed_day`.
- Event product already sold on a real day (e.g. real `GALETTE 8 PERS` 2021-01-09): the layer must not add a second row for that (day, article). → Task 3 test `test_event_layer_skips_existing_rows`.
- Event window on a closed day (e.g. 2 Feb on a closed Wednesday): no event sales that day. → Task 3 test `test_no_event_sales_on_closed_day`.
- 29 Feb 2024 (no analog date in 2021/2022 day-of-year terms): an analog must still be found. → Task 2 test `test_leap_day_has_analog`.
- Refund-only article days (net units ≤ 0): dropped from the real base, not stored as negative sales. → Task 1 test `test_real_base_drops_non_positive_units`.

---

### Task 1: Real daily base + schema

**Files:**
- Create: `src/ration/synth/app_sales.py`, `sql/003_app_sales.sql`
- Test: `tests/test_app_sales.py`

**Interfaces:**
- Produces: `COLUMNS: list[str]` = `["sale_date","article","units","unit_price_eur","revenue_eur","is_open","origin","event","issued_at","source"]`; `real_base(tickets: pd.DataFrame) -> pd.DataFrame` taking `sales_tickets` columns (`sale_date, article, quantity, unit_price_eur`) and returning COLUMNS minus `issued_at`/`source` (added in Task 4), `event = ""`, `origin = "real"`, `is_open = 1`. `unit_price_eur` = quantity-weighted mean price of the day. Each day in REAL_START..max(sale_date) with no sales gets one marker row `article = "__CLOSED__", units = 0, is_open = 0` (same convention as Task 2), so closed days are explicit everywhere.

- [ ] **Step 1: Write failing tests** `test_real_base_aggregates_day_article` (two lines of BAGUETTE same day, qty 1 and 2 at 0.90 → one row, units 3, revenue 2.70), `test_real_base_drops_junk_articles` (`.` and `ARTICLE 295` absent), `test_real_base_drops_non_positive_units` (a day with +1 and −1 → no row), `test_real_base_marks_closed_days` (sales on 2021-01-02 and 2021-01-04 only → 2021-01-03 has a single `__CLOSED__` row).
- [ ] **Step 2:** `uv run pytest tests/test_app_sales.py -v` → FAIL (module missing).
- [ ] **Step 3:** Implement `real_base`; write `sql/003_app_sales.sql`: `sales_app_daily` MergeTree ORDER BY (sale_date, article), types `Date, LowCardinality(String), UInt32, Decimal(9,2), Decimal(12,2), UInt8, LowCardinality(String), LowCardinality(String), DateTime('UTC'), LowCardinality(String)`; header comment saying rows with `origin='simulated'` are fictional.
- [ ] **Step 4:** Tests PASS.
- [ ] **Step 5:** Commit `Add real daily base for the app sales dataset`.

### Task 2: Simulated base by analog-day replay

**Files:** Modify `src/ration/synth/app_sales.py`; Test `tests/test_app_sales.py`

**Interfaces:**
- Consumes: `real_base` output.
- Produces: `pick_analog(target: date, rng: np.random.Generator) -> date` (a date in 2021-01-02..2022-09-30, same weekday, day-of-year distance ≤ 3 days ignoring year; candidates from both years when available, uniform seeded choice); `price_factor(day: date) -> float`; `simulated_base(real: pd.DataFrame, start: date, end: date, rng) -> pd.DataFrame`.

Algorithm for `simulated_base`, per target day: analog = `pick_analog`. If the analog is closed (its only row is `__CLOSED__`, or it has no rows) → emit one marker row `article = "__CLOSED__", units = 0, is_open = 0`. Else copy its rows; units = round(units × day_noise × article_noise), `day_noise ~ lognormal(0, 0.10)`, `article_noise ~ lognormal(0, 0.05)`; drop rows with units 0; × 1.24 if target is the eve of Easter Monday / Ascension / Whit Monday (`ration.events.easter_sunday`); price = latest real price of that article × `price_factor(target)`; origin `simulated`.

- [ ] **Step 1: Failing tests** `test_analog_same_weekday` (for 50 dates in 2023–2026, analog weekday == target weekday, |doy diff| ≤ 3), `test_leap_day_has_analog` (2024-02-29 returns a date), `test_closed_analog_gives_closed_day` (real frame missing the analog day → single `__CLOSED__` row, is_open 0), `test_price_factor` (`price_factor(date(2022,12,1)) == 1.0`, `date(2024,6,1)` ≈ 1.08×1.03, `date(2026,1,1)` ≈ 1.08×1.03×1.02×1.015), `test_simulated_base_reproducible` (same seed → `pd.testing.assert_frame_equal`).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `Replay real days to fill the missing sales years`.

### Task 3: Event-product layer

**Files:** Modify `src/ration/synth/app_sales.py`; Test `tests/test_app_sales.py`

**Interfaces:**
- Consumes: combined base (real + simulated) frame.
- Produces: `EVENT_PRODUCTS: list[EventProduct]` (dataclass: `article: str, event: str, price_eur: float, peak_units: float`); `event_profile(event: str, day: date) -> float` (0 outside window, 1 on peak day); `event_layer(base: pd.DataFrame, rng) -> pd.DataFrame`.

Products (price 2021 €, peak units/day): galette_season — `GALETTE 8 PERS` 16 / 25, `GAL POIRE CHOCO 4P` 8 / 8, `GAL POIRE CHOCO 6P` 12 / 7; chandeleur — `CREPES X6` 4.50 / 30; easter — `OEUF CHOCOLAT` 9 / 20, `NID DE PAQUES` 6 / 15, `BRIOCHE DE PAQUES` 7 / 12; mothers_day — `FRAISIER 6P` 22 / 15, `ENTREMETS 6P` 24 / 10; christmas — `BUCHE 4PERS` 14 / 15, `BUCHE 6PERS` 21 / 12, `BUCHE 8PERS` 28 / 8, `BRIOCHE DE NOEL` 6 / 10; new_year_eve — `PAIN SURPRISE` 35 / 6, `PETITS FOURS X20` 18 / 10.

Profiles: galette_season 1–31 Jan, 1.0 on 6 Jan and on the first two Saturdays/Sundays of January, decaying linearly to 0.15 by 31 Jan otherwise (0.5 on 1–5 Jan). chandeleur 30 Jan–4 Feb: 1.0 on 2 Feb, 0.4 on ±1 day, 0.15 otherwise. easter: holy week Mon–Thu 0.3, Fri 0.6, Sat 1.0, Sun 0.8. mothers_day: Thu 0.2, Fri 0.4, Sat 0.8, Sun 1.0. christmas 18–24 Dec: 0.1 rising linearly to 0.5 on 23 Dec, 1.0 on 24 Dec. new_year_eve 29–31 Dec: 0.2, 0.5, 1.0.
Units = round(peak_units × profile × lognormal(0, 0.15)), only on open days, only where (day, article) is absent from base. Price × `price_factor` for days after `REAL_END`. origin `simulated`, `event` = event name.

- [ ] **Step 1: Failing tests** `test_event_products_only_in_window` (all rows' (event, sale_date) have `event_profile > 0`), `test_epiphany_is_galette_peak` (expected galette units on 6 Jan ≥ on 20 Jan over seeds), `test_event_layer_skips_existing_rows`, `test_no_event_sales_on_closed_day`, `test_every_year_has_every_event` (on a synthetic always-open base 2021-01-02..2026-12-04, each event present every year whose window falls inside the span).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `Add event products to the app sales dataset`.

### Task 4: Build, load, wire-up, docs

**Files:** Modify `src/ration/synth/app_sales.py`, `Makefile`, `docs/DECISIONS.md`; Test `tests/test_app_sales.py`

**Interfaces:**
- Consumes: Tasks 1–3, `ration.ingest._common.day_end_utc`, `reload_table`, `ration.db.query_df`.
- Produces: `build(tickets: pd.DataFrame, end: date = SIM_END, seed: int = SEED) -> pd.DataFrame` (COLUMNS, sorted by sale_date, article, revenue = units × price rounded to cents); `load() -> int` (reads `sales_tickets`, builds, reloads `sales_app_daily` from `sql/003_app_sales.sql`); `main()`; Make target `build-app-sales`.

- [ ] **Step 1: Failing tests** `test_build_columns_and_labels` (columns == COLUMNS; origin real only for sale_date ≤ REAL_END and source kaggle; simulated rows have source starting `simulated:`), `test_build_issued_at_end_of_day` (every issued_at == day_end_utc(sale_date)), `test_build_no_duplicate_day_article`, `test_build_reproducible`. Use a tiny real ticket frame (a few days in Jan 2021 and Sep 2022) and `end = date(2023,1,10)`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement; add Makefile target + help line; append DECISIONS entry (override of "real only" for this table, inflation assumptions, event volumes are assumptions, Favorita/Bread Basket unused).
- [ ] **Step 4:** `uv run pytest` and `uv run ruff check .` → all pass.
- [ ] **Step 5:** `make build-app-sales`, then check in ClickHouse: min/max date, rows by origin, galettes per January per year, bûches on 24 Dec per year, monthly units 2023 vs 2021 within ±20 %.
- [ ] **Step 6:** Commit `Build the app sales dataset in ClickHouse`.
