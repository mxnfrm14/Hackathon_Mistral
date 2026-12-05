# Round 1 agents: choose what Timestral forecasts — design

Date: 2026-12-05. Status: draft, awaiting approval.

## Intent

RATION's specialist agents must decide **what** gets forecast, not just read a forecast someone
else chose (brainstorm §1: "the LLM chooses which metrics to measure"). Round 1 is that step:
each agent explores the bakery's data with calculation tools, then asks for the weekly series it
needs, with a reason. The pipeline builds those series, sends them to Timestral, and stores the
forecasts in ClickHouse. A **round 2** (later, out of scope here) reads the stored forecasts and
analyses them; this design only has to make them easy to find.

Today `agents/` is a separate uv project (own `ration` package, Rungis products, synthetic data
provider, tools that assume a forecast already exists). It is not connected to the main
pipeline (`src/ration`: ClickHouse, Timestral client, events calendar, Langfuse tracing).

## Goals

- `agents/` merged into `src/ration/agents/`, one package, one uv project.
- A tool catalogue: the metrics of `docs/METHODOLOGY.md` as functions, plus four bakery tools
  decided with the user: **recipes → ingredient needs**, **bake (fournil) hours**, **days of
  cover vs shelf life**, **event uplift**.
- Six round-1 agents: Yield+Finance, Market, Quality, Storage, Staffing, **Events** (new,
  dedicated to event uplift). Each emits a `ForecastPlan`: the series it wants + why, the
  metrics it chose + why, and its observations.
- A deterministic orchestrator: dedupe requests, rebuild each series from ClickHouse with
  `issued_at <= T`, call Timestral, write everything to ClickHouse under one `run_id`.
- A read function for round 2: `load_forecasts(run_id)` / `latest_run(as_of)`.
- Langfuse: one trace per agent, one for the orchestrator (Timestral calls), cost per run.

## Non-goals

- Round 2 (forecast analysis), the planner, the contrarian, recommendations, guards. Their code
  is moved into the package but not wired.
- UI changes, the backtest, daily granularity, Google Trends, Metro prices.

## Anti-goals

- The LLM putting numbers into Timestral. An agent names a series; code builds it.
- Any series or tool output using a row with `issued_at > T` (tests must fail on it).
- Assumptions (recipes, bake minutes, shelf lives, stock, staff roster) shown as measured
  facts. Each carries `is_assumption` / `is_fictional` and a source.

## Constraints

- CLAUDE.md non-negotiables: anti-leakage, Langfuse per agent, everything in ClickHouse, nothing
  touches the real world, subagents never decide, fictional data labelled.
- Timestral via the existing client only (`ration.forecast.timestral.forecast_series`, event
  covariates from `ration.events`). Horizon 8 weeks, weekly series.
- Python 3.14, uv, Mistral Large 4 via the existing LLM wrapper.

## Approaches

- **A. Agent orders, pipeline executes — chosen by the user.** Agents return requests; code
  rebuilds series, dedupes, calls Timestral, stores. Leakage enforced in code, reproducible,
  few Timestral calls. The agent does not see the forecast in round 1 — that is round 2's job.
- B. Agent calls Timestral itself through a `submit_forecast` tool. Sees results at once, but
  duplicate calls, LLM-shaped values could reach Timestral, and round 1 eats round 2.
- C. No LLM in round 1, fixed series set. Reliable, but contradicts "the agent chooses".

## Design

### 1. Package merge

- Move `agents/src/ration/{agents,conclusion}` into `src/ration/`. Merge the agents'
  `LLMClient` (tool-calling, usage) into the main LLM layer and its tracing helpers into
  `ration.observability.tracing` so there is one of each. Delete `agents/pyproject.toml`,
  `agents/uv.lock`, `agents/Makefile`, `agents/.venv`; port `agents/tests` to `tests/`.
- Drop `SyntheticDataProvider` and the Rungis product list. Keep the runner loop
  (`run_agent`: max iterations, Pydantic output, numeric grounding check, Langfuse spans).

### 2. Data access (`ration.agents.data`)

`BakeryData(as_of)` — one object per decision instant `T`. Every query filters
`issued_at <= T`. Sources:

| Source | Use | Notes |
|---|---|---|
| `sales_app_daily` | units per article per day — **the only sales source** (not `sales_tickets`, `sales_daily` or the external datasets) | `origin` real/simulated, `event` column |
| `butter_pricing`, `egg_pricing`, `milk_pricing`, `sugar_pricing`, `flour_indice` | ingredient prices | text columns; some fields hex-encoded latin-1; `sugar_pricing` has its header as a row; flour index stops 2025-01 |
| `stock_levels` (new) | current stock per ingredient | **fictional** initial values, `is_fictional = 1` |
| `ration.events` | calendar | known in advance, not leakage |

Price rows have no publication date: **builder's call** — `issued_at = observation date + 7
days` (conservative), recorded in `docs/DECISIONS.md`. Monthly/irregular prices become weekly
by carrying the last known value; the series metadata says so.

### 3. Assumption tables (`ration.bakery`)

- **Recipes**: article → grams of flour, butter, eggs, sugar, milk per unit sold, generic
  values from public French bakery recipes, each row with a source URL. Covers the articles
  that make ≥ 95 % of units sold over the last 52 weeks (plus every event article); the rest
  are reported as unmapped with their unit share. `is_assumption = 1`.
- **Bake minutes per unit** per article (same coverage), assumption with source.
- **Shelf life** per ingredient (days), assumption with source.
- **Staff roster** (bakers, weekly hours, leave): fictional, `is_fictional = 1`.
- **Storage capacity** per ingredient: fictional.

### 4. Tools (`ration.agents.tools`)

Deterministic, read-only, JSON in/out, all through `BakeryData`. Errors return `{"error"}`.

From `METHODOLOGY.md`:
- `price_history(ingredient, weeks)` — weekly price, staleness of the last point.
- `price_episodes(ingredient, weeks)` — §3 rule (> 8 % over trailing 4-week mean): count and
  dates of past episodes, and whether the latest week is in one.
- `carrying_cost(kg, price, weeks_held)` — §11.4 (`r = 8 %`/year simple).
- `saving_at_quantiles(...)` — §11.4, implemented now but registered for round 2 (needs forecasts).
- MAE/pinball/coverage (§4) and €/kg, fill rate, waste rate (§5) are evaluation metrics: reused
  from `ration.forecast.metrics` / backtest, **not** round-1 tools.

New (decided with the user):
- `sales_history(article | article_group, weeks)` — weekly units, real vs simulated share.
- `ingredient_need(ingredient, weeks)` — weekly kg = Σ units × recipe grams; reports unmapped share.
- `bake_hours(weeks)` — weekly fournil hours = Σ units × minutes; vs roster hours available.
- `days_of_cover(ingredient)` — stock ÷ mean daily need (last 4 weeks) vs shelf life;
  flags `cover_exceeds_shelf_life`. Round 2 can call it with a forecast need instead.
- `event_uplift(event, article | ingredient)` — per past year ≤ T: event-week units ÷ mean of the
  4 preceding non-event weeks; share of simulated rows in the numbers.
- `calendar(weeks)` — events in the 8-week horizon (`ration.events.events_in_horizon`).
- `series_catalog()` — what can be forecast (below), with last known week and length.

### 5. Series catalogue (what an agent may request)

| kind | target | built from |
|---|---|---|
| `article_units` | one article or a named group (e.g. `galettes`) | `sales_app_daily` |
| `ingredient_kg` | flour, butter, eggs, sugar, milk | sales × recipes |
| `ingredient_price` | same ingredients | price tables |
| `bake_hours` | all | sales × bake minutes |

`ForecastRequest {kind, target, reason}` — validated against the catalogue (unknown kind/target
is sent back to the agent as an error, like a bad tool call). Each request's key is
`kind:target`.

### 6. Agents (`ration.agents.roles`)

| Agent | Angle | Typical tools |
|---|---|---|
| yield_finance | cost of waiting, carrying cost, cash | price_history, price_episodes, carrying_cost, ingredient_need |
| market | price episodes, seasonality | price_history, price_episodes, event_uplift |
| quality | perishability, waste risk | days_of_cover, ingredient_need, sales_history |
| storage | stock vs capacity | days_of_cover, ingredient_need |
| staffing | fournil hours vs roster | bake_hours, calendar, event_uplift |
| events | which events fall in 8 weeks and how big they were | calendar, event_uplift, sales_history |

Output `ForecastPlan {agent, requests: [ForecastRequest], metrics_chosen: [{name, why}],
observations: [str], key_numbers: [KeyNumber]}`. No verdict, no decision (that is round 2).
Prompts rewritten for the bakery; the Events agent must name every event in the horizon.

### 7. Orchestrator (`ration.agents.round1`)

1. Run the six agents in parallel (each one Langfuse trace, `session_id = run_id`).
2. Collect requests, dedupe by key, keep the list of requesting agents and reasons.
3. Build each series with `BakeryData` (≤ T), weekly, gaps as `None`. Refuse a series whose last
   point is > 13 weeks before T (e.g. flour index) — stored as `skipped` with the reason.
4. Call `forecast_series(values, 8, event covariates)`; P10/P50/P90 from native quantiles.
5. Write to ClickHouse and return a `Round1Result`.

### 8. Storage (`sql/004_forecast_round.sql`)

- `agent_runs` — run_id, agent, round, as_of, plan JSON, usage, cost_eur, trace_id, issued_at.
- `forecast_requests` — run_id, series_key, kind, target, requested_by Array, reasons Array,
  status (`forecast`/`skipped`), skip_reason.
- `forecasts` — run_id, series_key, kind, target, unit, issued_at (= T), target_week, p10, p50,
  p90, model_size, source, n_history, is_assumption_based.
- `stock_levels` — ingredient, kg, issued_at, is_fictional, source.

Round 2 reads with `load_forecasts(run_id)` and `latest_run(as_of)`.

### 9. Entry point

`make round1 AS_OF=2026-12-07` (default: the Monday after the last sales day, 06:00 UTC) →
`python -m ration.agents.round1`. Prints the run_id, series forecast/skipped, cost, trace URLs.
That default horizon covers Christmas, galette, Chandeleur.

### 10. Tests (offline, fake LLM, mocked Timestral)

- Anti-leakage: every tool and the series builder, given rows after T, never returns them;
  a deliberately leaky builder makes the test fail.
- Recipes conversion, bake hours, days of cover, event uplift, price episode rule on fixed data.
- Dedupe and catalogue validation; skipped stale series.
- End-to-end round 1 with a scripted LLM: plans → requests → forecasts rows written.

## Calls made while writing (not discussed with the user)

- Price `issued_at` = observation date + 7 days; monthly prices carried weekly.
- Price series used: Rungis wholesale ("Grossistes") lines in €/kg (butter plaquette, eggs per
  unit converted to kg at 60 g/egg, UHT milk €/L ≈ €/kg). Other lines ignored.
- Stale series cut-off: 13 weeks. Flour index (ends 2025-01) is therefore skipped, reported.
- Event uplift is measured on `sales_app_daily`, whose event products are simulated from our own
  assumptions: the tool reports the simulated share so round 2 can discount it (the user expects
  round-2 checkers to verify this).
- Agents run in parallel and do not see each other's plans in round 1.
- Default decision instant: Monday 2026-12-07 06:00 UTC.

## Left to the builder

- Exact recipe/bake-minute/shelf-life values (sourced, labelled); fictional stock, capacity
  and roster values; article groups.
- How the LLM client and tracing helpers are merged; file layout inside `ration.agents`.
- Prompt wording, max iterations, parallelism.
