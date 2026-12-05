-- Forecast-round tables. Stock levels are entered by hand (or FICTIONAL when is_fictional = 1).
CREATE TABLE IF NOT EXISTS stock_levels (
  ingredient LowCardinality(String),
  kg Float64,
  issued_at DateTime('UTC'),
  is_fictional UInt8,
  source String
) ENGINE = MergeTree ORDER BY (ingredient, issued_at);

-- Round 1: one row per agent run (plan_json holds the ForecastPlan, error the failure message).
CREATE TABLE IF NOT EXISTS agent_runs (
  run_id String,
  round UInt8,
  agent LowCardinality(String),
  as_of DateTime('UTC'),
  status LowCardinality(String),
  plan_json String,
  error String,
  usage_json String,
  cost_usd Nullable(Float64),
  trace_id String,
  created_at DateTime('UTC')
) ENGINE = MergeTree ORDER BY (run_id, agent);

-- Round 1: one row per distinct requested series (merged across agents).
CREATE TABLE IF NOT EXISTS forecast_requests (
  run_id String,
  series_key String,
  kind LowCardinality(String),
  target String,
  requested_by Array(String),
  reasons Array(String),
  status LowCardinality(String),
  detail String,
  n_history UInt32,
  last_known_week Nullable(Date),
  unmapped_unit_share Float64,
  simulated_share Float64,
  is_assumption_based UInt8
) ENGINE = MergeTree ORDER BY (run_id, series_key);

-- Timestral forecasts: P10/P50/P90 per target week, issued at the decision instant.
CREATE TABLE IF NOT EXISTS forecasts (
  run_id String,
  series_key String,
  kind LowCardinality(String),
  target String,
  unit LowCardinality(String),
  issued_at DateTime('UTC'),
  target_week Date,
  p10 Float64,
  p50 Float64,
  p90 Float64,
  model_size LowCardinality(String),
  source LowCardinality(String)
) ENGINE = MergeTree ORDER BY (run_id, series_key, target_week);
