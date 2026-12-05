-- Real bakery sales: Kaggle "French Bakery Daily Sales" (matthieugimbert/french-bakery-daily-sales),
-- one row per ticket line, 2021-01-02 -> 2022-09-30. Loaded by `make ingest-sales`.
--
-- Anti-leakage: a ticket line is known when it is rung up, so issued_at = sold_at.
-- Source times are local (Europe/Paris, assumed) and stored here in UTC.
-- Negative quantities are refunds/corrections from the till, kept as-is.

CREATE TABLE IF NOT EXISTS sales_tickets (
  source_row UInt32,
  sale_date Date,
  sold_at DateTime('UTC'),
  issued_at DateTime('UTC'),
  ticket_number UInt64,
  article LowCardinality(String),
  quantity Int32,
  unit_price_eur Decimal(9, 2),
  source LowCardinality(String)
) ENGINE = MergeTree ORDER BY (sale_date, ticket_number, source_row);

-- Daily totals per article. A day's total is only final when the shop closes, so its
-- issued_at is local midnight at the end of that day (in UTC), not the last sale time.
CREATE OR REPLACE VIEW sales_daily AS
SELECT
  sale_date,
  article,
  sum(quantity) AS units,
  sum(quantity * unit_price_eur) AS revenue_eur,
  count() AS ticket_lines,
  toTimeZone(toDateTime(sale_date + 1, 'Europe/Paris'), 'UTC') AS issued_at,
  any(source) AS source
FROM sales_tickets
GROUP BY sale_date, article;
