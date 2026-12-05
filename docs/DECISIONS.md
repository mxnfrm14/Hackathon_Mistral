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
  (EUR per million tokens). Prices are not hard-coded because the model is not final.
- Mistral SDK v3 imports from `mistralai.client` (`from mistralai import Mistral` no longer works).
- ClickHouse uses HTTPS on port 443, not 8443: the venue network blocks 8443 and 9440.
