# Decisions

## 2026-12-05 — Service layer

- All external services are reached through `src/ration/`: `config.py` (settings from `.env`),
  `db.py` (ClickHouse), `llm.py` (Mistral), `observability/tracing.py` (Langfuse),
  `services.py` (health check, `make check`). Other modules never build their own clients.
- Missing variables fail only when the service that needs them is first used, with an error
  naming the variable, so Langfuse/Mistral work before ClickHouse is configured.
- `db.get_clickhouse()` creates `CLICKHOUSE_DATABASE` if it does not exist.
- ClickHouse helpers record a Langfuse span only inside an active trace (no orphan traces).
- Cost per LLM call is computed from `MISTRAL_PRICE_INPUT_PER_MTOK` / `MISTRAL_PRICE_OUTPUT_PER_MTOK`
  (USD per million tokens, as on docs.mistral.ai/inference/pricing and as Langfuse displays).
- Mistral SDK v3 imports from `mistralai.client` (`from mistralai import Mistral` no longer works).
- ClickHouse uses HTTPS on port 443, not 8443: the venue network blocks 8443 and 9440.
- `mistral-large-latest` resolves to Mistral Large 4 (`mistral-large-4-0`). Prices set to
  $0.70 / $2.10 per million input / output tokens (Standard tier, checked 2026-12-05). Cost is
  only computed when the call uses MISTRAL_MODEL, since the prices belong to that model.
- Large 4 is a reasoning model: it returns thinking chunks then text chunks. Use `llm.text()`
  for the answer, and leave room in `max_tokens` or lower `reasoning_effort`.

## 2026-12-05 — Timestral

- Timestral is served by the team's API (`POST /forecast`, no auth, model Timestral-209M).
  Contract read from its `/openapi.json` and checked by hand; see `src/ration/forecast/timestral.py`.
- `TIMESTRAL_BASE_URL` is a comma-separated list tried in order: `http://localhost:8000`
  (same machine once deployed) then `https://timestral.soqabee.fr`.
- One series per call. Confirmed in the server code: a 2D input is a batch of independent
  series (B, T), and the API returns only the first one. Holiday covariates are supported by
  the `timestral` library (`known_covariates`) but not exposed by the API yet.
- Missing weeks are sent as `null`. p10/p50/p90 are read from the 21 served quantile levels.
- `TimestralForecastClient` implements the same `ForecastClient` contract as the baselines and
  only sends rows with `issued_at <= decision instant` (tested on the payload itself).
- 2026-12-05: the Timestral API (on the dev-timestral VM) was extended: a 2D input now returns
  one forecast per series, `known_covariates` (C, T + h) is accepted, and bad shapes give 422
  instead of 500. Backup on the VM: /opt/timestral/app.py.bak-20261205. It stays on 0.0.0.0:8000.

## 2026-12-05 — Event calendar (`src/ration/events.py`)

- Built from the brainstorm's [Proposé] calendar, limited to dates computable in advance:
  galette season (1–31 Jan), Chandeleur (2 Feb), Easter (holy week up to Easter Sunday),
  Mother's Day (the week before it; moved to June when on Pentecost), Christmas (18–25 Dec),
  New Year's Eve (26–31 Dec), and the count of French public holidays per week.
- Left out: school holidays and the August closure (need external data or merchant input).
- A week is flagged when the event window overlaps its 7 days. Windows are judgement calls,
  edit `EVENT_WINDOWS` to change them.
- These flags are sent to Timestral as `known_covariates` over history + horizon. Not leakage:
  the calendar is known at any decision instant. `TimestralForecastClient` is named
  "timestral_events" with the calendar and "timestral" without, so the backtest can compare.
---

## 2026-12-05 — Toolchain aligned on CLAUDE.md

**Decided.** Every Make target runs through `uv run`, so one tool owns the
environment: `pyproject.toml` + `uv.lock` are the source of truth and
`requirements.txt` is a secondary export (`uv export`). `data/` is gitignored as a
whole, per spec §4, rather than only `data/synth/`.

**Why.** The engine targets previously called bare `python3`, which resolved to a
`/usr/bin/python3` with no pandas — `make test` failed on a clean machine while
`uv run pytest` worked. Routing everything through `uv run` removes that class of
failure. Widening the ignore to `data/` matches the spec's target layout and covers
the merchant Excel when it lands.

**Not changed: `requires-python`.** It stays `>=3.11` in both `pyproject.toml` and
`uv.lock`. CLAUDE.md says Python is 3.14, but a newer commit on `master` resolved
the lock against `>=3.11`; narrowing the constraint here would have left the two
source-of-truth files inconsistent and blocked `uv sync` on a 3.11-3.13 machine.
`.python-version` pins 3.14, so local work still happens on 3.14. The engine code
uses no syntax newer than 3.11, so the wider floor is honest rather than a claim.

**Verification note.** `uv sync` could not complete here: the package index was
reachable at roughly 5-15 KiB/s and the needed wheels (pandas, numpy, plotly)
total ~24 MB, with `clickhouse-connect` absent from the cache entirely. The targets
were therefore exercised with `uv run --no-sync` against a `.venv` created with
`--system-site-packages` from an interpreter holding pandas 3.0.6, numpy 2.5.3,
plotly 7.1.0 and pytest. The commands are exactly the ones the Makefile issues;
only the sync step was skipped. `uv lock --check --offline` passes, so the lock is
consistent with `pyproject.toml`.

**Reversal cost.** Low.

---

## 2026-12-05 — Backtest engine built against interfaces

### Working against interfaces, not integrations

**Decided.** The engine talks to `ForecastClient` and `Strategy` protocols and
reads synthetic data. Nothing calls Timestral, ClickHouse, Langfuse or a `LLM`.

**Why.** None of those exist yet, and a backtest that cannot run until they do
would block every other workstream. The rule we held ourselves to: when the real
components arrive, only the *contents* of the interfaces change, never the engine.

**Reversal cost.** Low. A real `ForecastClient` subclass replaces
`default_clients()`; a real pipeline replaces `PipelineStrategy`.

### Consumption lag = 1 week, defined once

**Decided.** A purchase decided in week `W` arrives and covers demand of
`W + CONSUMPTION_LAG_WEEKS`, with the constant set to 1 in `config.py` and read
from there everywhere.

**Why.** The single most common way this kind of backtest goes wrong is two
modules disagreeing about whether a purchase helps this week or next. One
constant, imported, removes the argument.

**Reversal cost.** Low while the constant is the only source.

### Cost is charged at the purchase week, counted at the coverage week

**Decided.** A purchase is billed at the price of the week the order is placed
(what the shop actually pays), but it is attributed to the measured window when
the week it *covers* falls inside that window.

**Why.** Billing at the coverage week would let an early order look free. Counting
by purchase week instead would silently drop the stocking orders placed just before
the window opens, which is exactly when an early-buying strategy is doing its work.

**Reversal cost.** Low; it lives in `simulate_plan` and `run_strategy`.

### Simulator order inside a week: receive, expire, consume

**Decided.** Arrivals land first, then out-of-date lots are thrown away, then
demand is served oldest-first (FIFO).

**Why.** Expiring before consuming is deliberate. If we consumed first, stock that
was already out of date would mask a stockout, and waste would look better than it
is. A lot arriving in week `e` survives while `t - e <= shelf_life_days // 7`, so
strawberries (4 days) get zero whole weeks and a lot lives only its own week.

**Reversal cost.** Low, but any change invalidates the report numbers.

### Two doors to the realised market, deliberately named apart

**Decided.** `TruthStore.view(as_of)` is decision-facing: filtered to
`issued_at <= as_of`, refuses to go past the harness cursor, and records the
newest timestamp it served. `TruthStore.realised(product)` is engine-facing.

**Why.** Anti-leakage is rule #1, and a single accessor with a flag would make a
leak a subtle bug. With two names, a strategy calling `realised` is an obvious
mistake in review. The recorded watermark is what the test suite asserts against.

**Reversal cost.** Medium — several call sites, plus the anti-leakage tests.

### Seasonal naive is the default forecaster, for both variables

**Decided.** `default_clients()` returns `SeasonalNaiveClient` for `demand_kg`
*and* `purchase_price_eur`.

**Why.** Measured, not assumed. Persistence and spot both extend the last
observation flat, so a price forecast built on them can never rise and the
pipeline's forward-price trigger never fires: **0 of 81** decision weeks on
validation. Seasonal naive is the only baseline here that carries a forward price
movement, and it fires **4 of 81**. Using the same client for both variables also
keeps the comparison honest: every strategy sees the same pair.

**Consequence to remember.** Seasonal naive needs 52 weeks of history before its
first decision, so `make backtest` must never be pointed at the train slice
(decisions would start at week 0). Validation starts deciding at week 103.

**Reversal cost.** Low once Timestral is wired in.

### Pipeline trigger is pre-registered and deliberately narrow

**Decided.** Act only when the P50 price rises **> 8 %** over **4 weeks** *and*
`shelf_life_days >= 28`; buy **25 %** of the need early and credit that volume
against the week it was meant to cover. Thresholds were fixed in `config.py`
before any result was looked at.

**Why.** The credit ledger keeps total volume comparable to the baseline, so the
comparison isolates *timing* rather than volume. The 28-day gate is what makes
flour the only product where the rule can fire — correct, since strawberries would
rot and leeks only carry one week.

**Observed on validation (26 weeks).** Pipeline acts on flour in 4 weeks, 3 of
them useful. It is economically indistinguishable from `buy_as_needed`
(2.542 vs 2.543 €/kg) — which is the honest result on synthetic data, and is what
the report says.

**Reversal cost.** Any threshold change must be re-pre-registered, not tuned after
seeing the numbers.

### Placebo shift is non-negative

**Decided.** `PlaceboStrategy` shifts each order 0-2 weeks **forward**, seeded.

**Why.** An order cannot be placed in the past. Allowing negative shifts would hand
the placebo an impossible calendar. The cost is that the placebo arrives late and
under-fills (84 % vs 97 %), so it is a pessimistic null — noted in the report rather
than hidden.

**Reversal cost.** Low.

### The blind slice is sealed in code, not by discipline

**Decided.** `run_blind_test()` raises `PermissionError` unless `BLIND=1` is in the
environment. `make backtest` touches validation only.

**Why.** A rule that depends on remembering not to run something is not a rule. A
test asserts the guard fires.

**Reversal cost.** None — opening it is a one-off production step, by design.

### Figures embed plotly locally

**Decided.** `include_plotlyjs="directory"`.

**Why.** The CDN default would make the report fail to open offline, which is
exactly the situation on demo day. `reports/figures/` is gitignored because the
JavaScript payload is large and regenerable; `reports/backtest.md` stays tracked.

**Reversal cost.** None.

### Synthetic data is labelled synthetic everywhere

**Decided.** The report header, the honesty section and the generator docstrings all
say the data is synthetic.

**Why.** Hackathon rule. These numbers validate the engine, not the business, and a
reader who misses that will over-read the results.

**Reversal cost.** None.

---

## 2026-12-05 — Forecast module: which case, and why

The brief's decision tree asks three questions in order. The answer **changed
during the work**, and both answers are recorded because the change is the
interesting part.

**First: case C.** When this module was written, no teammate Timestral client
existed — the only occurrences of `timestral` in the repo were a docstring and a
tool description under `agents/`. The `mistralai` SDK was not installed here
either, so `describe_case()` reported **C** and the main model was the stub
oracle. Every non-model part of the module (baselines, quantile calibration,
metrics, savings, report, blindness guard) was built and tested against that,
which is why none of it depended on the model.

**Then: case A.** The team has since landed
`src/ration/forecast/timestral.py` — a real httpx client for the team-hosted API,
with the contract read from the server's own `/openapi.json`. So the tree's first
question now answers **yes**, and per the brief the correct response is to plug
into it and write *only* the adapter. That is exactly what
`src/ration/forecast/timestral_adapter.py` is, and `describe_case()` now reports:

```
case A — teammate adapter: ration.forecast.timestral.TimestralForecastClient
```

Nothing in their client was reimplemented or second-guessed. The stub oracle
stays in the module because it is still the honest floor for a checkout that
lacks the client, and because it is the quality ceiling the real model is
measured against.

**Reversal cost.** None in either direction: `default_client()` returns the
adapter when the team's client imports and the stub when it does not.

---

## 2026-12-05 — Two frame shapes, one validator

The brief specifies a **nine-column** forecast frame; the backtest engine and the
team's Timestral client both work with **four** (`target_week, p10, p50, p90`).
Making either side change would have been a bigger edit than the problem
deserves, and forcing nine columns on the engine would put this module's
attribution bookkeeping in the way of a consumer that does not want it.

So `base.py` names both: `CORE_COLUMNS` is the engine minimum, `FORECAST_COLUMNS`
adds the five metadata columns. `validate_forecast_frame` validates whatever
shape it is given and **returns the columns that were there** — it never invents
a missing `source`, because a guessed label is worse than an absent one.
`enrich_frame` is the explicit step that adds metadata, and only the adapter
calls it.

This also settled the leakage rule at the frame level. Rejecting any target at or
before `issued_at` broke the team's client, which forecasts from the last week it
has *seen*: with a lagging export that is the week containing the decision
instant, which has not finished, so its actual is genuinely unknown. The rule is
now "no target in a week that has already **ended** before the decision week",
computed against the Monday of the decision week.

**Reversal cost.** A caller wanting the strict rule can compare `target_week` to
`issued_at` itself.

---

## 2026-12-05 — Timestral keeps its own quantiles

The API serves 21 quantile levels and the client reads P10, P50 and P90 off them,
so the model emits quantiles **natively**. Per the pre-registered rule (see
`docs/METHODOLOGY.md` §11.3) that is the `native` method: the band is used as the
model produced it, and residual calibration is **not** applied on top.

`TimestralAdapter` therefore accepts a `calibrator` argument only so that the
report can treat every client uniformly, and deliberately does not use it.
Layering empirical residuals onto a band that already carries the model's own
uncertainty would count the same thing twice and would make the interval look
wider than the model believes it is.

`timestral_events` is a separate `source` value rather than a flag on
`timestral`, because the report groups by source: the two variants are two
models, and only one of them was given the event calendar.

**Reversal cost.** Set `QUANTILE_METHOD=residuals` for a client whose band is a
point estimate, as the baselines do.

---

## 2026-12-05 — Residual quantiles, calibrated wider than the brief

`QUANTILE_METHOD` defaults to `residuals`: `P_q(h) = y_hat(50) + F_h^{-1}(q)`
with `F_h^{-1}` the empirical quantile of the errors at horizon `h`. The P50 is
bias-corrected by the same machinery, not left raw. The gaussian sigma-only band
is not implemented, because a symmetric band asserts a symmetry that
promotional pricing contradicts.

**The deviation.** The brief says to collect residuals on the validation window.
Measured on this repository, that window is 26 weeks; with an 8-week horizon and
a rolling origin every 2 months it yields **2 origins**, and the 10th percentile
of two points is simply the smaller of two — not a percentile. The result was a
calibrator that fitted **zero** distributions and fell back to a degraded band
for every series. Widening the error bank to every week before the blind window
gives 96 distributions and real quantiles. Scoring and verdicts stay on
validation; only the bank of errors is wider, and the blind window stays sealed.

**Reversal cost.** One constant. Reverting it restores a degraded band, which the
report labels as degraded rather than hiding.

---

## 2026-12-05 — One calibrator per model, not one shared probe

The first implementation fitted a single calibrator on the most accurate
available model and applied its error quantiles to all of them. That is wrong in
a way that flatters the baselines and penalises nothing: folding persistence's
errors into the seasonal-naive band misstates both, and the report would then
compare models that were all wearing the same uncertainty.

Each client therefore owns its `calibrator`, fitted from its own errors. The cost
is one extra pass per model at startup; the benefit is that a wider band belongs
to the model that earned it.

**Reversal cost.** None — sharing would be a one-line change and would be wrong.

---

## 2026-12-05 — The latest-forecast origin leaves room behind it

`make forecast` issues one forecast at the newest date that still has
`horizon_weeks` of history after it, rather than at the newest week in the frame.
The stub oracle reads the generator's future and cannot answer past the end of
the data, so the naive choice would fail on the last eight weeks of every run. The
real model, when it arrives, will be able to forecast from the edge; the
constraint is the stub's, and it is documented where it bites.

**Reversal cost.** Change the origin selection; nothing downstream assumes it.

---

## Open questions

- **Timestral client.** Resolved twice over: the team's `TimestralForecastClient`
  implements the seam, and `forecast/timestral_adapter.py` is this module's case-A
  adapter onto the nine-column contract. Still open: wiring it into `make backtest`
  next to the baselines, and measuring what the event covariates add.
- **Metro price feed.** Not explored yet. `make metro-check` is the first action
  when the account is available.
- **Merchant Excel.** If the real file is shorter than two years, the backtest
  window shrinks and train/validation lose their year boundaries — see spec §12
  plan B.
- **Shared capacity across products.** Currently each product has its own shelf
  capacity and cash budget. A real shop shares both. Not modelled.
- **Holding cost beyond waste.** No refrigeration, labour or capital cost is
  charged for carrying stock.

---

## 2026-12-05 — Demo UI (Streamlit)

**Case detected: A, read-only.** The pipeline exists in `agents/` (auditors, contrarian,
planner, guards, `PipelineResult.to_dict()`), but as a separate uv project whose
`ration` package would shadow `src/ration`, and the UI must not run LLM calls. So the
UI does not import it: it reads the JSON the pipeline writes (`make ui-backend`,
`data/runs/`) and adapts it. The demo itself runs on frozen fixtures (`make ui`),
built by `ration.ui.build_fixtures` with the exact `DemoRun` contract.

**Fields the pipeline does not emit yet:** forecasts, product params, expected gain
interval, Langfuse trace URLs. Listed in `docs/UI.md`; without them the backend view
degrades (empty charts, approval blocked) rather than crashing.

**`size_cap` interpretation.** Spec §8 says "quantité totale ≤ 50 % du besoin P90". Read
literally on a full purchase plan it fails every normal plan, so the UI reads it as
the *anticipated* part: each week ≤ its P90 need + 50 % of next week's P90 need. To
align with the backend validators when they land.

**Fête scenario.** The recommended plan is valid and fills the cold room exactly in
S3 (350 kg), so one slider notch up trips `storage_cap` live with no preparation. The
alternative reading (default above capacity) would show a planner recommending an
invalid plan, which contradicts spec §8.

**Fixture capacity.** Poultry capacity is 350 kg in the fixture (the merchant's cold
room), not the 600 kg of the agents' synthetic params, to make the guard visible.
All fixture data is synthetic and labelled so.

**Display.** Screen text in English and compact sizes (15 px body, 14 px floor), at
Erwan's request (2026-12-05), replacing the French, projector-sized first version.
Error details hidden (`--client.showErrorDetails=none`); any exception shows a clean
message.

---

## 2026-12-05 — Real sales data in ClickHouse

**Decided.** Sales come from Kaggle "French Bakery Daily Sales"
(`matthieugimbert/french-bakery-daily-sales`, one row per ticket line, 2021-01-02 → 2022-09-30,
234,005 rows, 149 articles). Loaded by `make ingest-sales` (`src/ration/ingest/bakery_sales.py`,
schema `sql/001_sales.sql`). Public download through `kagglehub`, no credentials needed.

- `sales_tickets`: raw ticket lines. Times are read as Europe/Paris (the dataset gives no
  timezone) and stored in UTC. `issued_at = sold_at`. Negative quantities (refunds, 1,295 rows)
  and odd articles (`.`, `ARTICLE 295`) are kept as in the source; filtering happens downstream.
- `sales_daily` (view): totals per day and article, `issued_at` = local midnight ending the day,
  since a daily total is only final at closing.
- The load is a full reload (truncate + insert) and checks the stored row count.
- **Watch out for events:** event products are sparse. `GALETTE 8 PERS` sold 2 units (Jan 2021)
  and none in Jan 2022; `BUCHE 4/6/8PERS` sold 21 units, Dec 2021 only. Event effects will have
  to be read from core products (baguette, viennoiserie) as much as from event items.

## 2026-12-05 — Extra sales datasets in ClickHouse

**Decided** (user request). Three more real datasets, to study patterns the French bakery shows
poorly (event peaks, weather, promotions). None of them is our bakery: they are analysis
material, labelled by `source`. Loaded by `make ingest-extra` (`src/ration/ingest/`, schema
`sql/002_external_sales.sql`). Raw downloads are cached in `data/raw/` (gitignored).

- `chain_bakery_daily` — ddop "bakery" (PyPI `ddop` 0.7.6, sha256 pinned): 35 stores × 3
  anonymised products, daily, 2016-01-02 → 2019-04-30, 127,575 rows, with holiday, school
  holiday, rain, temperature and promotion flags. Holidays (6 Jan, 3 Oct, 1 Nov) point to a
  southern German chain, so times use Europe/Berlin. The source `weekday` column is shifted by
  one day (2016-01-02, a Saturday, is labelled FRI; Sunday closures fall on "SAT"), so it is
  dropped: derive weekday from `sale_date`. Christmas is clear: demand ~87 on 18–20 Dec, ~157
  on 24 Dec, 0 on 25–26. Licence: package is BSD-3 (LICENSE) / MIT (setup.py); the data's own
  origin and licence are not stated.
- `basket_transactions` — The Bread Basket (Kaggle `akashdeepkuila/bakery`, Edinburgh):
  20,507 items, 9,465 transactions, 2016-01-11 → 2017-12-03. No quantity, no price: basket
  analysis only.
- `favorita_bakery_daily` + `favorita_holidays` — Corporacion Favorita "Store Sales" (Kaggle
  competition, read from the Hugging Face mirror `t4tiana/store-sales-time-series-forecasting`
  at a pinned commit). BREAD/BAKERY family only: 54 Ecuadorian supermarkets, daily,
  2013-01-01 → 2017-08-15, 90,936 rows; 350 holidays/events. Licence: Kaggle competition data,
  redistributed by a third party; fine for analysis, do not republish it.
- `issued_at`: daily rows = local midnight ending the day. Favorita holidays = local midnight
  starting the holiday (announcement date unknown, so never earlier than the day itself).
  Bread Basket items = time of sale.

## 2026-12-05 — App sales dataset (`sales_app_daily`)

**Decided** (user request). The app reads one complete daily per-article history for one
French bakery, 2021-01-02 → 2026-12-04, even though part of it is fictional. This is an
exception to "sales are real, not synthetic" for this table only. Design:
`docs/superpowers/specs/2026-12-05-app-sales-dataset-design.md`. Built by
`make build-app-sales` (`src/ration/synth/app_sales.py`, `sql/003_app_sales.sql`).

- `origin = real` (2021-01-02 → 2022-09-30): Kaggle French bakery, net daily units; junk
  articles (`.`, `ARTICLE 295`) and refund-only days dropped.
- `origin = simulated`, `source = simulated:analog-replay` (2022-10-01 → 2026-12-04): each day
  replays a real day with the same weekday, nearest in the year, with lognormal noise
  (σ 0.10 per day, 0.05 per article). 20–31 Dec, 1 Jan and the fixed public holidays replay
  the same date instead (Christmas and New Year's Eve weeks kept). Easter-tied days (holy week,
  Easter Monday, Ascension, Whitsun) replay the same offset from a real Easter. Ordinary days
  never replay either kind.
- 2022 inflation is not applied on top: real prices through Sep 2022 already include it.
- Known quirks: the real shop changed its Wednesday closing in 2022, so simulated Wednesdays
  open or close depending on the replayed year; the crêpes window (30 Jan–4 Feb) is wider than
  `EVENT_WINDOWS["chandeleur"]`; real 2021–2022 days also get simulated event rows, so split
  by `origin` when you need real-only figures.
- Prices: latest real price × assumed inflation (2023 +8 %, 2024 +3 %, 2025 +2 %, 2026 +1.5 %).
  Assumptions, not measured: replace with an INSEE index if the team gets one.
- Day before Easter Monday / Ascension / Whit Monday: ×1.24 (ddop holiday-eve uplift).
- `source = simulated:event-layer`: galettes (January), crêpes (Chandeleur), Easter items,
  Mother's Day cakes, bûches (18–24 Dec), New Year's Eve items, every year, on the
  `ration.events` windows, never on a closed day and never where the real day already sells
  the article. Peak volumes are assumptions (e.g. 25 `GALETTE 8 PERS` on Epiphany, 35 bûches
  on 24 Dec), listed in `EVENT_PRODUCTS`.
- A closed day is one `__CLOSED__` row with `is_open = 0`. `issued_at` = Paris midnight
  ending the day.
- Favorita and Bread Basket are not used by the generator (not French, not daily per article).

## 2026-12-05 — Round-1 agents choose what Timestral forecasts

**Decided** (user). Design: `docs/superpowers/specs/2026-12-05-forecast-round-agents-design.md`.

- Approach A: each agent explores with tools and returns forecast *requests* (series + reason);
  the pipeline dedupes, rebuilds every series from ClickHouse with `issued_at <= T`, calls
  Timestral and stores the forecasts. The LLM never puts numbers into Timestral.
- `agents/` is merged into `src/ration/agents/` (one package, one uv project).
- Tools = the metrics of `docs/METHODOLOGY.md` (price episode §3, carrying cost and saving at
  quantiles §11.4) plus four bakery tools: recipes → ingredient needs (generic sourced values,
  labelled assumptions), bake (fournil) hours, days of cover vs shelf life, event uplift.
  MAE/pinball/coverage and €/kg, fill rate, waste rate stay evaluation metrics, not round-1 tools.
- Six round-1 agents: Yield+Finance, Market, Quality, Storage, Staffing, and a dedicated
  **Events** agent (closes the brainstorm's open question on an Events agent).
- `sales_app_daily` is the only sales source.
- Round 2 (forecast analysis by other agents) comes later and reads the stored forecasts.
- Builder's calls, not discussed: price `issued_at` = observation date + 7 days, monthly prices
  carried weekly; Rungis wholesale lines in €/kg (eggs at 60 g, milk 1 L ≈ 1 kg); series whose
  last point is > 13 weeks old are skipped (flour price index ends 2025-01, so no flour price
  forecast); event uplift reports the simulated share; agents run in parallel without seeing
  each other; default decision instant Monday 2026-12-07 06:00 UTC.
- Google Trends left out for now.

## 2026-12-05 — Bakery assumption tables

**Builder's calls** (`src/ration/bakery.py`). All values are ASSUMPTIONS from generic public
recipes (URLs in `SOURCES`), not this bakery's recipes; stock, capacity and roster are FICTIONAL.

- Recipes in grams per unit sold (eggs 60 g each) for the top-95 % articles of
  `sales_app_daily` (52 weeks before 2026-12-07) plus every event article, built from a dozen
  archetypes scaled per article (e.g. baguette flour 180 g, croissant 45 g flour + 25 g butter,
  galette 8 pers 300 g flour + 330 g butter + 150 g eggs + 140 g sugar). Archetypes share
  source URLs; accuracy is approximate on purpose.
- Not mapped (reported as unmapped share by tools): CAFE OU EAU, BOISSON 33CL, TRAITEUR, SUCETTE.
  Chocolate is not a tracked ingredient (OEUF CHOCOLAT keeps only dairy/sugar share).
- Bake minutes per unit are unsourced estimates (0.9 min baguette, 1.6 croissant, 18 galette);
  `SOURCES["bake_minutes:*"]` says so. Where no matching public page was found the recipe source
  is `estimate (no matching source)` (cookies, financier, petits fours, entremets, fraisier,
  sandwiches, chocolate egg). Bûches are sized per person (4 pers: 80 g flour, 160 g eggs,
  100 g butter), far breton 250 g flour; buttercream butter and brioche butter are estimates.
- Shelf life (days): flour 180, butter 45, eggs 28, sugar 540, milk 7 (food.unl.edu/food-storage,
  all five figures checked on the page).
- Fictional: 4 bakers (35-39 h/week, summer leave weeks), max 6 h overtime per baker-week,
  temp staff 16 EUR/h; initial stock flour 700 kg, butter 80, eggs 40, sugar 120, milk 50;
  capacities 1500/200/120/300/150 kg.

## Price lines used by `BakeryData` (`src/ration/agents/data.py`)

Chosen after inspecting the live tables. Text columns that hold hex are latin-1 bytes (decoded).
Price `issued_at` = observation date + 7 days; weekly series carry the last known price forward.

- **Butter** (`butter_pricing`): seller Grossistes, market "MIN de Rungis : beurre, fromage
  (mensuel)", unit "BEURRE pasteurisé", already EUR/kg (about 5.3 in 2026-10). The sibling line
  "... plaquette 250g" is ~10 % higher, so it is also a per-kg price, not per 250 g: no x4.
- **Eggs** (`egg_pricing`): seller Grossistes, market "MIN de Rungis : Suf" (the oe ligature is
  lost in the source), unit "euro HT les 100 pièces"; EUR/kg = price / 100 / 0.06 (60 g/egg).
- **Milk** (`milk_pricing`): name "LAIT UHT demi écrémé brique", unit "euro TTC le litre"
  (retail price incl. VAT; the HT lines stopped in 2018-2020), litre taken as kg.
- **Sugar** (`sugar_pricing`): monthly average EUR/ton / 1000; the header row stored as data is
  skipped; the month is observed at its end.
- **Flour** (`flour_indice`): price INDEX (unit "index", not EUR/kg), observed at month end;
  the series ends 2025-01, so it is stale (> 13 weeks) for any 2026 decision.
- Stock: table `stock_levels`; falls back to `bakery.INITIAL_STOCK_KG`, labelled fictional.

## 2026-12-05 — Agent round on the Timestral forecasts (`src/ration/agents/`)

**Decided with Erwan (2026-12-05).**
- The pipeline that lived in `agents/` (separate uv project, stub forecast, Rungis
  products) is **migrated into the main package**: it shares `config`, `llm`, tracing and
  the real Timestral client, and no longer shadows `src/ration`. `agents/` is left in
  place, untouched, until the team agrees to delete it.
- **One round covers the whole bakery**, not one product: the planner arbitrates between
  ingredients (shared cash, shared cold room) and staffing, and outputs one `BusinessPlan`.
- **Events agent added** (brainstorm [Ouvert] → decided). It runs first and its note goes to
  every specialist and to the planner. **Contrarian not kept** in this round.
- **Data is built by a teammate.** The agents code against `DataProvider`
  (`docs/AGENTS_DATA_CONTRACT.md`); a SYNTHETIC fixture bakery stands in until then.

**Flow.** Forecasts (one Timestral call per series: sales per product, usage and price per
ingredient, event calendar as covariates) → events agent → 5 specialists in parallel
(yield_finance, quality, market, storage, staffing) → planner → deterministic guards →
`PENDING_HUMAN`. JSON in `data/runs/`, ClickHouse with `--clickhouse`.

**Metric choice.** Each specialist has a catalog subset (`roles.py`); the LLM chooses which
metrics to compute and must say why (`metrics_chosen`). The arithmetic is plain Python
(`metrics.py`), and the runner refuses a metric outside the agent's catalog. Every quoted
number is checked against tool outputs (`numeric_grounding` score in Langfuse).

**Verdicts are domain-neutral** (`ACT / WATCH / BLOCKED / CALM`) instead of the spec's
`BUY_*`, because Staffing and Storage verdicts are not about buying. The planner decides
`ACT` or `NO_ACTION`; spec decisions (BUY_NOW, STAGGER...) become per-recommendation text.

**Guards (outside the LLM).** Unanimous CALM → NO_ACTION; purchase of an item a brief marks
BLOCKED → removed and put on the watch list; unknown items removed; quantity above free zone
capacity flagged; specialist or planner silent on an event in the horizon flagged; missing
brief or events note flagged; status forced to PENDING_HUMAN.

**First live check of step 0 (fixture data, real Timestral, as_of 2021-12-13).** 19 series in
4.5 s. Galette weeks forecast at ~1.06x January 2021; bûche forecast at **0** for Christmas
because the history starts in January 2021 (the model never saw a Christmas). That is the
case the events agent exists for: it must report `forecast_captures_it = UNKNOWN/NO`.

**Not done.** No live LLM run yet (no `.env` on this machine). UI still reads the old
`agents/` JSON shape; the new `data/runs/round-*.json` shape needs an adapter in
`ration.ui.sources`. School holidays and the August closure are still absent from the
calendar.

**Reversal cost.** Low: `run_round` is one function; the provider seam isolates the data.

## 2026-12-05 — Two agent packages merged side by side

**Builder's call** (Maxence delegated it). Maxence's round-1 agents (agents choose what
Timestral forecasts, real ClickHouse data) and Erwan's agent round (5fe9d86: agents
evaluate the forecasts, planner, guards, fixture data behind `DataProvider`) were written in
parallel and both created `src/ration/agents/` with the same module names. Both are kept:

- Round 1 stays in `src/ration/agents/` (`make round1`).
- Erwan's round moves to `src/ration/agents/round2/` unchanged except import paths
  (`make agents`, `python -m ration.agents.round2`). It is the "round 2" of the round-1 design.
- Duplicated today, to unify later: `data`, `llm_client`, `runner`, `schemas`, `store`,
  `tools`. Next step: implement round 2's `DataProvider` on `BakeryData` and the round-1
  forecasts in ClickHouse, so round 2 stops using the synthetic fixture.
- `tracing.enabled()` was added on both sides; one copy kept.

## 2026-12-05 — First live round-1 run

`make round1 AS_OF=2026-12-07` → run_id `998d110c729f4b42b0030a6f6931564a`. Six agents ok, total
Mistral cost $0.16, 12 distinct series requested (dedupe merged 33 requests), 11 forecast, 88
forecast rows. `ingredient_price:flour` skipped as stale (flour index ends 2025-01), as designed.
Last complete sales week is 2026-11-23 (sales end Friday 2026-12-04, so that week is incomplete).
Galette forecast peaks the week of 2027-01-04 (P50 ≈ 196), bûches 14–27 Dec, butter need and
bake hours peak late Dec / early Jan. All app-sales series are 100 % simulated after 2022-09:
round 2 must keep that in mind. Final review fixed a shared ClickHouse session under parallel
agents (`autogenerate_session_id=False`), added Mistral retries and `MISTRAL_TIMEOUT_MS`.

## 2026-12-05 — Review of the agent rounds and Timestral, and what was fixed

Full check of the repo (offline suite, live services, live round 1, three code reviews).
Fixed the same day:

- **Mistral retries.** Every 5xx is retried (`"5XX"`; a Cloudflare 520 failed the staffing
  agent in a live round-1 run) and the retry budget is `2 x timeout + 60 s`, because the SDK
  never retries once the elapsed time exceeds the budget. Round 2 uses the same policy and
  `MISTRAL_TIMEOUT_MS`.
- **`make round1`** no longer inherits `AS_OF = 2021-12-13` from `make agents`.
- **Round 1.** A plan that does not name every upcoming event in `events_considered` is sent
  back to the model. A failed agent keeps its usage, cost and trace id. `agent_runs` is
  written last, so `latest_run` never returns a run without forecasts. Crossed quantiles are
  clamped and a non-finite one fails the series. `MAX_ITERATIONS` is 12.
- **Round 2 guards** (`agents/round2/guards.py`, see its docstring). Removed or capped:
  CALM briefs force NO_ACTION even when an agent failed; purchases above the P90 need net of
  stock; extra hours above the P90 gap; zero quantities; items or zones marked BLOCKED.
  Flagged only: a BLOCKED overall verdict with no item, cumulative zone capacity, cash, shelf
  life. `guard_notes` written by the LLM are dropped.
- **Round 2 forecasts.** Week 1 is the decision week for every series: a series whose last
  visible week lags is forecast `gap` extra steps and those are dropped (same rule as
  round 1), and a series more than 13 weeks old is an error. Each point carries `lead_weeks`.
- **Round 2 pipeline.** Any agent failure is recorded instead of crashing the round. A
  planner failure gives a guarded NO_ACTION plan and the briefs are still saved. A leakage
  error still stops the round. Timestral calls run inside a `ration.forecasts` trace.
- **ClickHouse.** `make agents` writes to ClickHouse (`--clickhouse`); `round_forecasts` has a
  `provenance` column; failed agents are stored with status `ERROR`.
- **`weekly_values`** keeps the latest revision of a week and rejects off-grid weeks.

Known and NOT fixed (need a decision or a design):

- **Round 2 still runs on the SYNTHETIC fixture.** No `DataProvider` exists on `BakeryData`,
  and round 2 calls Timestral itself instead of reading round 1's `forecasts` table. The two
  rounds also use different series keys and tables.
- **The fixture has no Christmas before 2021-12-13** (history starts 2021-01), so Timestral
  forecasts 0 bûche at the default `make agents` date. Real data has 156 weeks.
- **Synthetic market publication time.** `ISSUED_AT_OFFSET` publishes week W on the Monday of
  W at 06:00, so a decision that Monday already sees W's full-week demand and price. The
  backtest and forecast-quality reports are optimistic by one week. Round 2's contract says
  the opposite ("never its Monday"). Changing it changes every backtest number: team call.
- **Sums of quantiles.** `need_p90_horizon`, `to_buy_p90` and `hours_needed_p90` are sums of
  weekly (or per-product) P90s. That is an upper bound of the P90 of the total, not the P90
  itself: read them as "conservative need", and the guards cap on them for that reason.
- **Round 1 lead time.** Round 1 forecasts `gap + 8` steps (up to about 20 for monthly
  prices) and stores 8 rows with no `lead_weeks` column in `forecasts`.
- **`TimestralForecastClient`** rejects a P10 of 0 (`validate_forecast_frame`), so it cannot
  serve intermittent bakery series. The rounds call `forecast_series` directly.
- **Dashboard.** `ui/sources.py` cannot read a round-2 run and falls back to the demo runs.
- **Dead code.** `src/ration/conclusion/` is not imported and still describes the Rungis
  design.

## 2026-12-05 — Dashboard and round 2 on the real data, no demo fixture

**Asked by Erwan:** link the front end and the backend so the screen stops showing test data.
The choices below are builder's calls.

- **Round 2 reads ClickHouse.** New `BakeryProvider` (`round2/bakery_provider.py`) implements
  `DataProvider` on `BakeryData`: this is the "next step" of the entry above. It is the default
  of `make agents`; the synthetic fixture needs `FIXTURE=1`. Round 2 still asks Timestral for
  its own forecasts (16 series); it does not reuse the round-1 forecasts stored in ClickHouse.
- **Products = article groups** of `bakery.ARTICLE_GROUPS` plus `other` (every other article
  with a recipe), so bakehouse hours cover the whole production. Bake minutes per unit are
  weighted by the units each article sold in the last 52 visible weeks.
- **`issued_at` of a weekly row** = the Monday after the week, 00:00 UTC; for a price, the later
  of that Monday and the quote's publication (observation + 7 days). Prices are cut at the last
  complete sales week so every series ends on the same week.
- **No flour price.** Flour only has a stale index: no price series, no price forecast, and
  `cash_committed` now refuses an item with no measured price instead of costing it at 0 EUR.
- **Zones.** The fictional per-ingredient capacities are summed into `dry` and `cold`.
  Finance (cash, weekly budget) is FICTIONAL and labelled; no source exists for it.
- **The dashboard reads `data/runs/*.json` as written by round 2** (`RoundRun` = `to_dict()`).
  The frozen scenarios (poultry, strawberries, flour), their generator and the slider
  validators are deleted: they described the Rungis retailer of the old spec. The merchant now
  edits the planner's lines (keep or drop, quantity) and two checks warn (zone capacity, cash).
- **Reverses "the UI never runs the pipeline".** The page has a "New round" button
  (`launch_round`, about $0.20) and a stock form that writes `stock_levels` with
  `is_fictional = 0`. Both act only on a click. Reason: without them the link is one-way and
  the stock can never stop being fictional.
- **Planner resilience.** The first live run lost six paid agent outputs to one planner
  timeout (180 s). The planner now gets a second attempt on a transport or API failure, the
  retry is reported in `errors.planner_retry`, and round 2 uses `MISTRAL_TIMEOUT_MS` and the
  round-1 retry policy.
- **Still not real, and labelled so on screen:** sales after 2022-09 (simulated replay), recipes
  (assumption), stock until entered, storage, finance, staff.

**Reversal cost.** Low for the provider (one class behind `DataProvider`). The old demo screen
is in git history (3d8994b).


## 2026-12-05 — Merge: two real-data providers for round 2

**Builder's call** (Maxence delegated the merge). Both sides wrote a `DataProvider` on
`BakeryData` the same day. Both are kept, one file each:

- `round2/bakery_provider.py`, `BakeryProvider` (Erwan): article groups + `other`, round 2
  calls Timestral itself. Used by the dashboard's "New round" button and `make agents-live`.
- `round2/round1_provider.py`, `RealBakeryProvider` + `load_round1` (Maxence): round 2 reads
  the forecasts round 1 stored, never calls Timestral again. `make agents` (`--round1`).
- `launch_round` takes an optional `forecasts`, so both paths save and store the same way.
- **Planner failure:** Erwan's retry (one extra attempt on a transport/API error) is combined
  with Maxence's "never lose the briefs": after the retry, or at once on an unusable plan, the
  round ends with `NO_ACTION` and the briefs instead of raising. A leakage error still stops it.
- Round-1 retries keep the SDK's `"5XX"` range (covers every Cloudflare 52x).
- To unify later: one provider (same products, same `issued_at` rules) behind both paths.
