# Dashboard

One Streamlit page (`src/ration/ui/app.py`). It shows the rounds the backend wrote: no demo
fixture, no frozen scenario. Text on screen and code are in English.

## Launch

```bash
make agents        # run one round on the ClickHouse data (Timestral + Mistral, costs tokens)
make ui            # open the dashboard on http://localhost:8501
```

`make agents` writes `data/runs/<run_id>.json`; the dashboard lists every file found there,
newest decision date first. With no run on disk the page says so and offers to run one.

## What the page shows

| Section | Content | Comes from |
|---|---|---|
| Header | Decision (`ACT` / `NO_ACTION`), planner summary, purchases, extra staff hours, run cost, one pill per dataset (real, simulated, assumed, fictional; hover for the full text) | `plan`, `cost_usd`, `provenance` |
| 1 · Events ahead | One card per event in the horizon: dates, measured past effect, whether the forecast already shows it | `events_note` |
| 2 · The forecasts | One series at a time (sales per product, need per ingredient, purchase price). **Solid line = measured, dashed line = Timestral forecast**, band = P10 to P90, events shaded | `forecasts.series[].actuals / .forecast` |
| 3 · The five audits | Verdict, confidence, headline numbers, alert, and the metrics each agent chose with its reasons | `briefs` |
| 4 · The plan | The planner's recommendations in an editable table (untick a line, change a quantity), guard notes, rejected alternatives, watch list | `plan` |
| 5 · Stock and capacity | Stock the run saw, need over the horizon, storage fill, bakehouse hours needed vs available, and a form to enter today's stock | `catalog.stock`, `facts` |
| 6 · Your decision | Approve, approve the modified plan, or reject | writes `data/decisions.jsonl` |

Nothing is ordered and nobody is contacted. Approving appends one line to
`data/decisions.jsonl` (`run_id`, `status`, `modified`, `approved_by`, `note`, each line with
its recommended and final quantity, the warnings shown, and the datasets that are not real).

## The two actions that reach the backend

Both happen only on an explicit click.

- **New round** runs `ration.agents.round2.launch.launch_round` in the page: forecasts, the
  six agents, the planner, guards. It calls Mistral and Timestral (about $0.20, a few
  minutes), writes the JSON and the ClickHouse rows, then shows the new run.
- **Save the stock** appends hand-entered counts to the ClickHouse table `stock_levels`
  (`is_fictional = 0`), through `ration.agents.store.write_stock_levels`. A count is stamped
  with the time it is saved, so a round only uses it if its decision date is later (rule #1).
  Until a count is entered, the stock is the fictional initial stock and is labelled so.

## Contract with the backend

The page renders a `RoundRun` (`src/ration/ui/contract.py`), which is
`RoundResult.to_dict()` of `src/ration/agents/round2/pipeline.py` read as is. Field names are
the pipeline's own; unknown fields are ignored. `tests/test_ui.py` builds its round with the
real pipeline on the real-data provider (offline tables, scripted LLM), so a change of the
backend JSON fails the tests instead of breaking the screen.

Display-only fields the pipeline adds for the page, all deterministic: `catalog.products`,
`catalog.ingredients` (label, unit, shelf life, storage zone), `catalog.stock` (quantity,
`issued_at`, `is_fictional`) and `catalog.events_in_horizon`.

## Checks on the edited plan

`src/ration/ui/checks.py`, recomputed on every edit. They warn, they do not decide:

- purchases kept per storage zone above the zone's free capacity (`facts.zones`);
- estimated cost above the cash available (`facts.finance`).

The planner's own guard notes (`plan.guard_notes`) are shown in the same banner.

## Settings

| Variable | Default | Use |
|---|---|---|
| `RATION_RUNS_DIR` | `data/runs` | where the rounds are read |
| `RATION_DECISIONS_PATH` | `data/decisions.jsonl` | where decisions are appended |
| `MISTRAL_TIMEOUT_MS` | `180000` | per-request timeout of every agent call, the planner included |
