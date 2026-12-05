# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Source of truth

`ration-spec-v3-hackathon-mistral.md` is the base product spec for RATION (Timestral forecast → specialist subagents → Mistral Large 4 planner → human approval). It is in French. Read its relevant sections before building anything, and follow its section 0 ("Instructions pour l'agent de code"). `Rules.md` has the hackathon rules.

**`docs/brainstorm-2026-12-05.md` overrides the spec wherever they conflict.** In that file, only items marked **[Décidé]** are settled. Items marked [Proposé] or [Ouvert] still need the user's approval: don't build on them as if they were decided. A full design doc will go in `docs/superpowers/specs/` once the brainstorm is finished.

The repo is at the start: only a stub `main.py` exists, and it is broken (`langfuse.trace()` no longer exists in Langfuse SDK v5). The target layout (`src/ration/...`, `sql/`, `Makefile`, `docs/`) is in spec §4. Work phase by phase (§12) and don't move on until the current phase's acceptance criteria are met.

## Decided direction (differs from the spec)

- **Domain: a French bakery**, not a Rungis food retailer. Ignore the spec's poultry / smoked salmon / strawberries examples.
- **Scope:** beyond purchasing, RATION helps the business optimize stock, supply, and finances, while watching product quality and market trends.
- **Outputs:** ingredient purchase recommendations, plus staffing recommendations (extra staff) when needed. Stock sell-through drives the needs.
- **Data:**
  - Sales come from a real public bakery dataset found online, not from synthetic data.
  - Ingredient purchase prices come from Rungis and Metro market data.
  - Only the initial stock levels are fictional.
- **Forecasts:** Timestral, 8 weeks maximum. Shorter segments are fine.
- **Agents (one per specialty):** Yield+Finance (merged), Quality, Market, Storage, and Staffing (new). Each agent chooses which metrics to measure and states why. Then each one draws conclusions for its own domain, and the planner concludes.
- **Events (galette des rois, Christmas, Easter, etc.) must be anticipated by the agents. This is critical.**
- **UI:** a dashboard showing recommendations, editable stock (entered by hand at first), and charts where a **solid line = measured data** and a **dashed line = forecast**.

## Commands

- Use **uv**: `uv add <pkg>` for dependencies, `uv run <cmd>` to run anything. `pyproject.toml` + `uv.lock` are the source of truth, and `requirements.txt` is a secondary export.
- Python is **3.14** (`.python-version`, `requires-python >=3.14`), even though the spec says 3.11+.
- Lint: `uv run ruff check .`. Formatting runs automatically on edit through a hook in `.claude/settings.json`.
- Tests: `uv run pytest`. They are required for validators, anti-leakage, and metrics.

## Environment

- Secrets live only in `.env`, which is gitignored. Never commit secrets or print `.env` contents.
- The template file is named `.env.exemple` (sic), not `.env.example` as the spec says. It uses `LANGFUSE_BASE_URL`, not `LANGFUSE_HOST`. Keep the template in sync when adding vars (Metro, ClickHouse, etc.; see spec §4).
- Required now: `MISTRAL_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`.

## Non-negotiable rules

- **Never invent an API.** For Timestral and Metro, use the exact syntax from the starter kit. Otherwise write a stub with an explicit `TODO(starter-kit)` and ask the user.
- **Anti-leakage is rule #1.** Every row and forecast carries `issued_at` (UTC). A decision at time T may only use data with `issued_at <= T`. Tests must fail on leakage.
- Every agent run is traced in Langfuse (one trace per agent plus the planner), with cost per run.
- Everything lands in ClickHouse: raw data, forecasts (with `issued_at` and `model_size`), and agent outputs.
- Nothing touches the real world: no orders, no supplier emails. Recommendations are written only as `PENDING_HUMAN`.
- Subagents never decide. Only the planner produces a recommendation. If all briefs are `CALM`, the result is `NO_ACTION`.
- Label synthetic or fictional data (for example the initial stock) as such everywhere.
- The blind backtest runs **once**. Don't run it during development. The test window is not decided yet: the spec's "last 6 months" contains no holiday peak in the sales dataset, so don't pick a window without the user.
- Log cuts and choices in `docs/DECISIONS.md`.

## Conventions

- Code, comments, identifiers, README, and **commit messages are in English**. Only the pitch is in French.
- Make small, frequent commits. Committing to `master` is fine, and a branch is fine when useful.
