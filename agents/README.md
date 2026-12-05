# RATION agents

```
forecast (Timestral, stub for now)
   │
   ├── yield     money: cost of waiting, net saving after carrying cost, cash and budget
   ├── market    trends, seasonal events (Christmas, Epiphanie, Chandeleur, Easter...),
   │             is the announced price episode a reliable signal (event study)
   ├── quality   shelf life, expected waste, age of the stock on the shelf
   ├── storage   stock, cold-room capacity, saturation, closures, school holidays, rushes
   └── staffing  hours needed vs hours available, leave, temps, hiring lead times
        │  five AgentBriefs, in parallel, one Langfuse trace each
        ▼
   planner (draft) ──► contrarian (challenges the draft) ──► planner (revision, if challenged)
        ▼
   deterministic guards ──► PENDING_HUMAN (a human approves everything)
```

- Auditors never decide: they emit an `AgentBrief` (verdict `BUY_FAVORABLE | BUY_RISKY |
  BLOCKED | CALM`, sourced key numbers, alert, notes, rationale).
- The contrarian never decides either: it emits a `ChallengeReport` (`AGREE | CHALLENGE |
  OBJECT`, objections with severity and evidence, questions for the human).
- Guards (outside the LLM): unanimous `CALM` forces `NO_ACTION`; a `BLOCKED` or missing
  brief forbids `BUY_NOW`; status is always `PENDING_HUMAN`; a HIGH contrarian objection is
  surfaced to the human.
- Every number in a brief is checked against the tool outputs (`ungrounded_numbers`,
  Langfuse score `<agent>.numeric_grounding`).

## Code

| Path | What |
|---|---|
| `agents/src/ration/agents/shared/schemas.py` | `AgentBrief`, `Conclusion`, `ChallengeReport` |
| `agents/src/ration/agents/shared/data.py` | `DataProvider` interface + seeded `SyntheticDataProvider` (anti-leakage) |
| `agents/src/ration/agents/shared/tools.py` | the 13 read-only tools and their JSON schemas |
| `agents/src/ration/agents/shared/runner.py` | tool-calling loop (max 8 iterations, Pydantic output, tracing) |
| `agents/src/ration/agents/roles/*.py` | one system prompt + tool list per agent |
| `agents/src/ration/conclusion/` | planner prompt and deterministic guards |
| `agents/src/ration/agents/pipeline.py` | orchestration |

## Run

```bash
cd agents
make setup            # then fill MISTRAL_API_KEY (and Langfuse keys) in agents/.env
make test             # offline, uses a scripted fake LLM
make agents-demo PRODUCT=smoked_salmon AS_OF=2026-12-07
```

## Not done yet (TODO)

- Timestral: `SyntheticDataProvider.forecast` is a seasonal stub built from past data only.
- ClickHouse: a `ClickHouseDataProvider` implementing `DataProvider`; write briefs to `agent_outputs`.
- The full validator suite of the spec (section 8) on top of the guards.
- Calendar: school holidays and closures are approximate; staff roster is invented.
