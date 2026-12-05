---
name: phase-check
description: Check RATION progress against the spec's phase acceptance criteria (§12) and report what's done, what's missing, and what to cut. Use when asked "where are we", "are we on track", "what's next", or before moving to the next phase.
---

Check the repo against the phase plan in `ration-spec-v3-hackathon-mistral.md`.

1. Read spec §12 (phases P0–P3, acceptance criteria, cut rule, "never cut" list, Plan B) and §15 (start-up checks).
2. Work out the current phase from what exists in the repo (files from the §4 layout, Makefile targets, `docs/`, tests). If $ARGUMENTS names a phase (e.g. `P2`), check that one.
3. For each acceptance criterion of that phase, check it with real evidence: the file exists, the make target exists and runs, `uv run pytest` passes, and so on. Don't assume. When a check needs external services (ClickHouse, Langfuse, Timestral), say so instead of guessing.
4. Check the "never cut" items as well: anti-leakage tests, baselines, Langfuse tracing plus cost per run, HITL, `NO_ACTION`, `shelf_life_gate`, synthetic labels, and the single backtest.
5. Report briefly:
   - ✅ done / ❌ missing / ⚠️ partial, one line each with evidence
   - The next 3 concrete tasks
   - If behind schedule, what to cut next according to the cut order (Market → Quality → multiple UI sliders → bonus figures)

Don't change any code. This skill only reports.
