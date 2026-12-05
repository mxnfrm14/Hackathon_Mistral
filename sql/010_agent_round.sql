-- Agent round outputs: forecasts the agents evaluated, every agent output, the plan.
-- Data written here may be SYNTHETIC/FICTIONAL: see the `provenance` column.

CREATE TABLE IF NOT EXISTS round_forecasts (
  run_id String,
  issued_at DateTime('UTC'),
  kind LowCardinality(String),
  item LowCardinality(String),
  model LowCardinality(String),
  model_size LowCardinality(String),
  provenance String,  -- JSON: which datasets behind this forecast are real / SYNTHETIC / FICTIONAL
  target_week Date,
  horizon_week UInt8,
  p10 Float64,
  p50 Float64,
  p90 Float64
) ENGINE = MergeTree ORDER BY (run_id, kind, item, target_week);

CREATE TABLE IF NOT EXISTS agent_outputs (
  run_id String,
  created_at DateTime('UTC'),
  as_of DateTime('UTC'),
  agent LowCardinality(String),
  status LowCardinality(String),
  output String,
  input_tokens UInt32,
  output_tokens UInt32,
  cost_usd Nullable(Float64),
  trace_id String,
  provenance String
) ENGINE = MergeTree ORDER BY (run_id, created_at, agent);
