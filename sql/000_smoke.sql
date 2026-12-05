-- Smoke-test tables: prove the ClickHouse <-> Mistral <-> Langfuse loop works.
-- Data here is SYNTHETIC and only used by `make smoke`.

CREATE TABLE IF NOT EXISTS smoke_sales (
  run_id String,
  day Date,
  issued_at DateTime('UTC'),
  product LowCardinality(String),
  units UInt32,
  source LowCardinality(String)
) ENGINE = MergeTree ORDER BY (run_id, day);

CREATE TABLE IF NOT EXISTS smoke_agent_outputs (
  run_id String,
  created_at DateTime('UTC'),
  as_of DateTime('UTC'),
  agent LowCardinality(String),
  model String,
  output String,
  prompt_tokens UInt32,
  completion_tokens UInt32,
  trace_id String
) ENGINE = MergeTree ORDER BY (run_id, created_at);
