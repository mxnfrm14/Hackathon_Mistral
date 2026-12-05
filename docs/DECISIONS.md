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

The brief's decision tree asks three questions in order. Answered at the moment
the module was written, from what actually exists in the repository:

**A — does a teammate's Timestral client already exist?** **No.** The only
occurrences of `timestral` in the repo are a docstring and a tool description
under `agents/`. There is no importable adapter, so there is nothing to plug
into and nothing to rewrite.

**B — are the `mistralai` library and a key usable?** **Depends on the host,**
and that dependence is the point of `describe_case()`. The key is present in
`.env` on this checkout; the SDK is **not installed** in this environment. So
`describe_case()` reports **C** here and the main model is the stub oracle. On a
host with `mistralai` installed it reports **B** and the same code path builds a
`TimestralClient`. Both branches are implemented and both are exercised by
`tests/test_forecast_timestral.py`; neither is a placeholder for the other.

**C — nothing above.** The `StubForecastClient` reads the history through
`load_history()` and returns the generator's future with gaussian noise whose
sigma grows with the horizon, tagged `source='stub'`. It exists so the rest of
the pipeline never blocks on the modelling work.

`reports/forecast_quality.md` prints the detected case in its header, so the
branch is auditable from the report rather than remembered from a conversation.

**Reversal cost.** Filling in `StarterKitTransport.medians()` — roughly twenty
lines — moves the checkout from C to B without touching the client, the frames,
the metrics or the report.

---

## 2026-12-05 — No Timestral endpoint was invented

There is no starter kit in the repository, and no configuration file documents a
Timestral base URL, a route or a request schema. Inventing one would produce a
client that looks finished and fails at the first real call, which the brief
forbids explicitly.

So the transport is a single seam — `TimestralClient.request`, reached through
`ForecastTransport.medians()` — that raises `TimestralNotConfigured` with a
message beginning `TODO(starter-kit)`, naming the missing base URL environment
variable (`TIMESTRAL_BASE_URL`) and the request it could not make. A guessed
endpoint silently returns wrong numbers; a raised TODO cannot.

`MistralChatTransport` shows the shape of a direct `mistralai` call — the real
SDK import, `from mistralai.client import Mistral`, which is the v3 path — but
deliberately contains **no prompt**. The prompt is the modelling task; a made-up
one would be as misleading as a made-up endpoint.

**Reversal cost.** One method body.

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

- **Timestral client.** Blocked on the starter kit's exact syntax. `ForecastClient`
  is the seam; we have not guessed an endpoint (see `docs/METHODOLOGY.md`).
- **Metro price feed.** Not explored yet. `make metro-check` is the first action
  when the account is available.
- **Merchant Excel.** If the real file is shorter than two years, the backtest
  window shrinks and train/validation lose their year boundaries — see spec §12
  plan B.
- **Shared capacity across products.** Currently each product has its own shelf
  capacity and cash budget. A real shop shares both. Not modelled.
- **Holding cost beyond waste.** No refrigeration, labour or capital cost is
  charged for carrying stock.
