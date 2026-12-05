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
