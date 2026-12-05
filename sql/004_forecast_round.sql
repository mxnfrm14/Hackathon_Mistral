-- Forecast-round tables. Stock levels are entered by hand (or FICTIONAL when is_fictional = 1).
CREATE TABLE IF NOT EXISTS stock_levels (
  ingredient LowCardinality(String),
  kg Float64,
  issued_at DateTime('UTC'),
  is_fictional UInt8,
  source String
) ENGINE = MergeTree ORDER BY (ingredient, issued_at);
