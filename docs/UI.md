# Demo UI

One Streamlit page (`src/ration/ui/app.py`) built for a 3-minute jury demo on a 16:9
projector. It **reads** results; it never runs the pipeline, never calls an LLM, never
orders anything. Text on screen and code are in English.

## Launch

```bash
make ui            # frozen demo runs (default). No API key, no network.
make ui-backend    # runs written by the pipeline to data/runs/ (falls back to the demo runs)
```

Open http://localhost:8501. The three scenarios are one click each at the top:

| Scenario | Product | What the jury sees |
|---|---|---|
| 1 · Holiday peak | Poultry | Price peak in W3 (Christmas week), active briefs, `STAGGER`, saving with its 80 % interval. The W3 slider fills the cold room exactly: **one notch up (+10 kg) turns the banner red** (`storage_cap`) and disables "Approve". Back down, "Modify then approve" becomes available. |
| 2 · The refusal | Strawberries | Quality `BLOCKED` (4-day shelf life), red badge, `ESCALATE` with the rejected alternatives. |
| 3 · The silence | Flour | Four `CALM` briefs, `NO_ACTION`, no plan: "The signal is calm. Buy as usual." |

Approving or rejecting appends one line to `data/decisions.jsonl` (`status`
`APPROVED`/`REJECTED`, `modified`, `approved_by`, `note`, the plan, the validator
results). Override the path with `RATION_DECISIONS_PATH`.

## Fixtures or backend

- `--demo` (default, or `RATION_UI_MODE=demo`): reads `src/ration/ui/fixtures/demo_week.json`.
- `--backend` (or `RATION_UI_MODE=backend`): reads every `*.json` in `RATION_RUNS_DIR`
  (default `data/runs/`), one file per run. Each file is either a `DemoRun` or the raw
  output of the agents' CLI, which is adapted:

  ```bash
  cd agents && uv run python -m ration.agents.cli --product poultry --as-of 2026-12-07 \
      > ../data/runs/poultry.json
  ```

  If nothing is readable, the screen shows the demo runs and says so.

## Change the run date

- Fixtures: `uv run python -m ration.ui.build_fixtures --run-date 2026-12-08`, then commit
  the JSON. Weeks shift with the date; the holiday band keeps its calendar dates.
  `tests/test_ui.py` checks the committed file matches the generator's default date, so
  revert to the default (`make ui-fixtures`) before committing, or change `RUN_DATE`.
- Backend: run the pipeline with `--as-of YYYY-MM-DD`; the screen shows each run's date.

## Contract with the backend

The UI renders a `DemoRun` (`src/ration/ui/contract.py`). Brief, conclusion and order
fields are named as in `agents/src/ration/agents/shared/schemas.py`.

| Field | Type | Pipeline today |
|---|---|---|
| `run_date` | ISO date | `as_of` ✓ |
| `product` | str | ✓ |
| `is_synthetic` | bool | ✓ |
| `briefs[]` | `agent, product, verdict (BUY_FAVORABLE/BUY_RISKY/BLOCKED/CALM), confidence 0-1, key_numbers[{label, value, unit, source}], alert, rationale` | ✓ (dict keyed by agent, adapted) |
| `conclusion` | `decision (BUY_NOW/STAGGER/ESCALATE/NO_ACTION), rationale, rejected_alternatives[{option, reason}], orders[{product, channel, weeks_plan[{week, kg, expected_price_eur}]}], guard_notes[]` | `final` ✓ |
| `conclusion.expected_gain_eur` | `{p10, p50, p90}` | **missing** (gain card hidden) |
| `conclusion.escalation_target` | str | **missing** (optional) |
| `forecasts[]` | `product, variable (purchase_price_eur/demand_kg), target_week (Monday ISO), p10, p50, p90, issued_at` — 12 weeks | **missing** (charts empty) |
| `product_params` | `product, label, shelf_life_days, capacity_kg, initial_stock_kg, initial_stock_days_left, budget_cap_eur?, channel` | **missing** (validators block approval) |
| `events[]` | `label, start, end` (holiday band) | missing (optional) |
| `challenge` | `stance, summary, objections[]` | `challenge` ✓ (adapted) |
| `run_cost_eur` | float | `cost_eur` ✓ (needs price env vars) |
| `langfuse_trace_ids` | `{agent: trace_id}` | `trace_ids` ✓ |
| `langfuse_trace_urls` | `{agent: url}` | **missing**: links become clickable once provided |

To plug the real pipeline in, add the **missing** fields to `PipelineResult.to_dict()`
(the `SyntheticDataProvider` already computes forecasts, product params and stock).

## Client-side validators

`src/ration/ui/validators.py`, recomputed on every slider move, same rules as spec §8.
Stock model: week *w* purchases arrive on day 7*w* and expire on day 7*w* + shelf life;
P50 demand is served first-expiring-first-out, evenly over the week.

- `shelf_life_gate`: no purchased kg expires unsold.
- `storage_cap`: stock right after each delivery ≤ `capacity_kg`.
- `size_cap`: each week ≤ its P90 need + 50 % of next week's P90 need; total cost ≤
  `budget_cap_eur` when set.
- `price_sanity`: plan prices within [0.5 × P10 ; 2 × P90] of the price forecast.

When the backend ships its own validators (`TODO(validators)` in `guards.py`), the UI
should call them instead and keep this module as the visual spec.
