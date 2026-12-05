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

## Open questions

- **Timestral client.** Resolved: `TimestralForecastClient` implements the
  `ForecastClient` seam on the team-hosted API, contract read from its source (see the
  "Timestral" section above). Still open: wiring it into `make backtest` next to the
  baselines, and measuring what the event covariates add.
- **Metro price feed.** Not explored yet. `make metro-check` is the first action
  when the account is available.
- **Merchant Excel.** If the real file is shorter than two years, the backtest
  window shrinks and train/validation lose their year boundaries — see spec §12
  plan B.
- **Shared capacity across products.** Currently each product has its own shelf
  capacity and cash budget. A real shop shares both. Not modelled.
- **Holding cost beyond waste.** No refrigeration, labour or capital cost is
  charged for carrying stock.
