-- App sales dataset: one complete daily history (per article) for one French bakery,
-- 2021-01-02 -> 2026-12-04. Built by `make build-app-sales` (src/ration/synth/app_sales.py).
--
-- origin = 'real'      : Kaggle French bakery, 2021-01-02 -> 2022-09-30.
-- origin = 'simulated' : FICTIONAL rows (analog-day replay after 2022-09-30, and event
--                        products every year). source says which generator made them.
-- A closed day is one row with article '__CLOSED__', units 0, is_open 0.
-- issued_at = local (Europe/Paris) midnight ending sale_date, in UTC.

CREATE TABLE IF NOT EXISTS sales_app_daily (
  sale_date Date,
  article LowCardinality(String),
  units UInt32,
  unit_price_eur Decimal(9, 2),
  revenue_eur Decimal(12, 2),
  is_open UInt8,
  origin LowCardinality(String),
  event LowCardinality(String),
  issued_at DateTime('UTC'),
  source LowCardinality(String)
) ENGINE = MergeTree ORDER BY (sale_date, article);
