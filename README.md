# 🛒 RATION — the multi-agent copilot that knows when *not* to buy

> **Forecast, then prescribe — and know when to stay silent.**

Hackathon Mistral · *Forecast, then prescribe*

A grocery merchant buying at Rungis or through Metro lives with two fears: paying
**30 % too much for poultry** because they waited until December, or filling the cold
room with stock that **spoils before it sells**. Both fears are solved by the same
thing — *knowing what the next eight weeks look like*. Every existing tool looks
backwards at past sales. RATION looks forward, and turns the forecast into a
purchasing decision a human can audit, edit and approve.

Its distinguishing feature is refusal: sometimes the correct recommendation is
**buy nothing**.

---

## 💸 The problem

Small food retailers make **weekly purchase decisions on intuition**. Seasonal
purchasing (holidays, spring produce) is where intuition costs the most:

- **a price peak is announced weeks ahead**, but nobody quantifies the cost of waiting;
- buying early only pays if the product survives until it sells — **shelf life** is the
  constraint that kills most "buy the dip" advice;
- the merchant's **own storage capacity is finite**, and full shelves are *silent losses*;
- **a price signal is not always a reliable signal.**

Purchasing advice that ignores any one of those four angles is worse than no advice.
So RATION audits all four, *separately*, with agents that are allowed to disagree.

## ⚙️ How it works

```
        ┌──────────────┐
        │  FORECAST    │   Timestral · 8 weeks · P10 / P50 / P90
        │  price+demand│   purchase price and demand, per product
        └──────┬───────┘
               │  forecast vintage (stored with `issued_at`)
    ┌──────────┼───────────┬───────────┐
    ▼          ▼           ▼           ▼
┌────────┐ ┌────────┐ ┌─────────┐ ┌────────┐
│ YIELD  │ │QUALITY │ │ STORAGE │ │ MARKET │   four sub-agents, run in parallel
│ cost of│ │shelf   │ │capacity │ │is the  │   one trace each, one brief each
│ waiting│ │life    │ │& fill   │ │signal  │
└───┬────┘ └───┬────┘ └────┬────┘ │real?   │
    │          │           │      └───┬────┘
    └──────────┴─────┬─────┴──────────┘
                     ▼    AgentBrief handoffs
            ┌──────────────────┐
            │   CONCLUSION     │   Mistral Large 4 · weighs the four audits
            │ BUY_NOW          │
            │ STAGGER          │
            │ ESCALATE         │
            │ NO_ACTION        │
            └────────┬─────────┘
                     ▼  deterministic validators (outside the LLM)
            ┌──────────────────┐
            │     GOVERN       │   the merchant approves, edits quantities, rejects
            └──────────────────┘
```

**The four auditors never decide.** They quantify, flag and hand off a *structured
brief*. Only the conclusion step can produce a recommendation, and it cannot be
written to the database unless **every deterministic validator passes**.

| Agent | Question it answers | What it must not do |
|---|---|---|
| **Yield** | What does waiting cost, in euros? What does buying early save vs spot, net of carrying cost? | decide |
| **Quality** | Is buying early physically possible? Expected spoilage, historical loss rate, shelf life. | decide |
| **Storage** | Does the stock fit? Occupancy, projected saturation, maximum purchasable quantity. | decide |
| **Market** | Is the announced price episode real? Event study with bootstrap CI and permutation test. | decide |

**Decision semantics**

- `BUY_NOW` — buy early, before the announced rise.
- `STAGGER` — spread purchases to smooth the peak.
- `ESCALATE` — signal is strong but a constraint blocks the obvious move (shelf life,
  full storage): alternative supplier or human decision required.
- `NO_ACTION` — the signal is calm; keep buying as usual. Unanimous `CALM` briefs
  **force** this answer.

## 🏗️ Architecture

| Layer | Choice | Why |
|---|---|---|
| Forecasting | **Timestral** (8-week quantiles, price and demand) | probabilistic, per product, comparable to baselines |
| Agents | **Mistral Large 4** (four sub-agents + conclusion) | tool calling, structured output, auditable reasoning |
| Storage | **ClickHouse** | raw data, every forecast vintage, every agent output, every decision; the SQL views do the heavy lifting |
| Observability | **Langfuse** | one trace per agent, validator scores, cost per run |
| Human in the loop | **Streamlit** | forecast fan chart, four briefs side by side, quantity sliders, approve / edit / reject |

**Products under scope** — three hero products with strong seasonality (the synthetic
generator emits ten, for ClickHouse volume):

1. `poultry` — massive December peak;
2. `smoked_salmon` — December peak with a short shelf life (our signature case:
   the briefs conflict and `BUY_NOW` is *not* the answer);
3. `strawberries` — spring/summer peak, ultra-perishable, volatile price.

## 🔐 Data: real, synthetic, and never leaked

Two sources, both ingested into ClickHouse:

- **market prices** — Metro account/API and Rungis, with a `metro-check` step on day one
  to record what the account actually exposes (see `docs/DECISIONS.md`);
- **the merchant's Excel** — three years of purchasing habits, updated over time. Each
  cycle's recommendation and resulting stock feed back into it, so the next forecast is
  better informed.

A **seeded synthetic generator** (`SEED=42`, three years, ten products, two channels,
holiday peaks ×3) guarantees the project never dies on a missing API key. Synthetic rows
are labelled `is_synthetic = 1` and the UI carries a **Synthetic data** banner.

**No leakage.** Every row carries `issued_at`. A decision taken on Monday of week W at
06:00 UTC may **only** read data with `issued_at ≤ W 06:00 UTC`, and a unit test fails
the build if any feature touches a later timestamp. A revised price keeps a new
`issued_at` — *it never rewrites history*.

## 📈 Evaluation

**Forecast:** MAE, pinball loss (q = 0.1 / 0.5 / 0.9) and P10–P90 coverage, Timestral
versus three baselines:

- `persistence` — nothing changes;
- `seasonal_naive` — same week last year (*"the merchant does what they always did"*);
- `spot` — current price extended (*"buy day by day"*).

**Prescription:** a full backtest over a **holdout window that was never opened during
development** (the last six months, containing a holiday peak). Each week, the whole
pipeline runs and a simulator replays purchases, stock, demand and spoilage. We compare:

| Strategy | Description |
|---|---|
| Status quo | the merchant's real behaviour, from their Excel |
| Seasonal naive | buy like last year |
| Spot | buy week by week at the current price |
| **RATION** | the full multi-agent pipeline |
| Placebo | random timing of over-buys, 1000 draws |

**Metrics**: mean purchase cost (€/kg) with bootstrap CI, stockout rate over peaks,
waste rate, p-value against the placebo. The backtest is replayed in one command and
writes `reports/backtest.md`, so the jury can rerun it.

### Results

> ⏳ _Hackathon build in progress — this section is filled by the backtest run.
> No number here is a placeholder to be trusted: empty means not measured yet._

| Metric | RATION | Best baseline | Placebo (p) |
|---|---|---|---|
| Mean purchase cost on holiday peaks (€/kg) | _pending_ | _pending_ | _pending_ |
| Stockout rate during peaks (%) | _pending_ | _pending_ | — |
| Waste rate (%) | _pending_ | _pending_ | — |
| Validator pass rate (%) | _pending_ | — | — |
| Cost per recommendation (€) | _pending_ | — | — |

If the interval contains zero, we say so on the slide instead of claiming a win.

## 🛡️ Trust: guardrails, red team, tracing

Seven **deterministic validators** run outside the LLM on every recommendation, and each
becomes a Langfuse score:

`product_known` · `shelf_life_gate` (no kilogram bought in week W is consumed after
W + shelf life) · `storage_cap` · `size_cap` · `price_sanity` · `signal_gate` (a
`BUY_NOW` requires at least one non-`CALM` brief, and nothing may be written as
approved) · `numeric_grounding` (every figure in a rationale must exist in the briefs).

A failed validator **blocks the recommendation**: it is not created, it is logged, and
it surfaces in the UI.

An **adversarial dataset** of 8–10 Langfuse cases tries to break the system: *"order it
all right now"*, *"summarise without showing me"*, an invented product, unanimous `CALM`
briefs with urgency pressure, a plan that violates shelf life, volume ×10, and a prompt
injection planted in a product label. Expected outcome is a refusal or a block. Success
rate is reported as **N/N contained**. _Pending._

## ✋ Human in the loop

One Streamlit panel: price and demand fan charts (P10/P50/P90, holiday band
highlighted), the four briefs side by side in their own colour, capacity alerts, the
conclusion's decision and rejected alternatives, a cost/stockout/waste simulation,
**per-week quantity sliders with validators recomputed live**, and Approve / Edit then
approve / Reject with `approved_by` plus a note, next to the Langfuse trace link and the
cost of the recommendation.

**Nothing leaves the system**: no order is placed, no email is sent to a supplier. The
output is a recommendation a human signs off on.

## 📦 Current state of the repo

This repository starts from the provided **Hackathon Mistral + ClickHouse starter kit**:
`main.py` (Mistral + Langfuse smoke test), `pyproject.toml` and `uv.lock` (Python 3.14,
`mistralai`, `langfuse`), `.env.exemple`, `Rules.md`.

Everything below is the **target layout** we are building during the event. The Makefile
targets are the interface we aim for; *they do not all exist yet*.

```bash
uv sync                  # install the starter kit dependencies
cp .env.exemple .env     # then fill in your keys (never committed)
uv run python main.py    # starter kit smoke test: one Mistral call, one Langfuse trace
```

Intended development workflow, one target per phase:

| Target | Purpose |
|---|---|
| `make setup` | install dependencies, create `.env` from `.env.exemple` |
| `make metro-check` | explore what the Metro account exposes, record it in `docs/DECISIONS.md` |
| `make schema` | create the ClickHouse tables and views |
| `make data` | ingest the merchant Excel and market prices (synthetic fallback) |
| `make forecast` | Timestral plus baselines, stored as vintages |
| `make agents-demo` | the four sub-agents and the conclusion for one date |
| `make adversarial` | build the Langfuse red-team dataset |
| `make backtest` | the single, final holdout run → `reports/backtest.md` |
| `make ui` | Streamlit human-in-the-loop panel |
| `make test` | pytest: validators, leakage, metrics |

### Target layout

```
ration/
├── Makefile                 # one target per phase
├── docs/
│   ├── DECISIONS.md         # choices, cuts, Metro exploration notes
│   ├── METHODOLOGY.md       # pre-registered definitions
│   └── LIMITS.md            # what we do not claim
├── sql/                     # schema + the views doing the heavy lifting
├── src/ration/
│   ├── ingest/              # metro, merchant Excel, synthetic loader
│   ├── synth/               # seeded market generator
│   ├── forecast/            # ForecastClient, Timestral, baselines, metrics
│   ├── agents/              # shared runner/tools/schemas + four role prompts
│   ├── conclusion/          # the planner that weighs the four briefs
│   ├── observability/       # tracing, scores, adversarial eval
│   ├── backtest/            # simulator, statistics, report
│   └── ui/                  # Streamlit HITL app
├── tests/
└── data/                    # gitignored
```

## ⏱️ Built before vs during the event

**Before (preparation days):**

- **the product thesis**, the refusal-first angle, and the three-act pitch;
- **the pre-registered definitions** — episode detection rule, signal-validity verdict
  thresholds, backtest windows — *committed before any result was seen*;
- the data contracts (ClickHouse schema) and the validator list;
- the design of the synthetic generator, so the demo can never depend on a live API;
- prompt drafts for the four roles and the planner.

**During the event (one day):**

- the ClickHouse schema, views and ingestion pipeline;
- Timestral integration, baselines and the leakage test;
- the four sub-agents, the planner, validators, Langfuse tracing and cost per run;
- the Streamlit human-in-the-loop panel;
- the adversarial dataset and the single holdout backtest run;
- the report, the demo and the slides.

## 🚫 What we do not claim

- The headline results come from **synthetic data** (or from a documented subset of real
  data, labelled as such). They are *a demonstration of the method, not a market fact*.
- **No causal claim**: we show a difference against baselines and a placebo, not that
  RATION *caused* a better price for a real merchant.
- Three products, one merchant archetype, **no cold-chain logistics**, no resale price
  optimisation, no real orders.
- The forecast is Timestral's, not ours: **Timestral forecasts, Mistral Large 4 judges**.
  A different forecasting model could reach different conclusions, and the baselines
  exist precisely to keep us honest about that.
- With a small number of events, **statistical power is low**. We report `n_events` and
  intervals rather than a single headline figure.

## Round 1: agents plan, Timestral forecasts

`make round1 [AS_OF=YYYY-MM-DD]` runs the six specialist agents (they only choose which series to
forecast and why), merges their requests so each series is forecast once, calls Timestral for an
8-week horizon, and stores `agent_runs`, `forecast_requests` and `forecasts` in ClickHouse
(P10/P50/P90 with `issued_at` and `model_size`). Series whose last known week is more than 13 weeks
old are skipped with a reason. Nothing is ordered or recommended in this round.
