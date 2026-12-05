# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Source of truth

`ration-spec-v3-hackathon-mistral.md` is the product spec for RATION (a multi-agent purchasing copilot: Timestral forecast → 4 subagents → Mistral Large 4 planner → human approval). It is in French. Read its relevant sections before building anything, and follow its section 0 ("Instructions pour l'agent de code"). `Rules.md` has the hackathon rules.

The repo is at the start: only a stub `main.py` exists. The target layout (`src/ration/...`, `sql/`, `Makefile`, `docs/`) is in spec §4. Work phase by phase (§12) and don't move on until the current phase's acceptance criteria are met.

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
- Subagents never decide. Only the planner produces a recommendation. If all four briefs are `CALM`, the result is `NO_ACTION`.
- Label synthetic data as synthetic everywhere.
- The blind backtest (last 6 months) runs **once**. Don't run it during development.
- Log cuts and choices in `docs/DECISIONS.md`.

## Conventions

- Code, comments, identifiers, README, and **commit messages are in English**. Only the pitch is in French.
- Make small, frequent commits. Committing to `master` is fine, and a branch is fine when useful.
