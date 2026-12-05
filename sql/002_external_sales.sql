-- Extra real sales datasets, used to study patterns (events, weather, promotions) that the
-- French bakery alone does not show well. None of them is "our" bakery: label them as such.
-- Daily rows get issued_at = local midnight ending the day (a daily total is final at closing).

-- ddop "bakery" (PyPI package ddop 0.7.6): a German bakery chain (holidays point to southern
-- Germany), 35 stores x 3 anonymised products, daily, 2016-01-02 -> 2019-04-30.
-- The source `weekday` column is shifted by one day and is NOT loaded: derive it from sale_date.
-- Weather is observed on the day, so it carries the same issued_at as the demand.
CREATE TABLE IF NOT EXISTS chain_bakery_daily (
  sale_date Date,
  store UInt16,
  product UInt16,
  demand Float64,
  is_holiday UInt8,
  is_holiday_next2days UInt8,
  is_schoolholiday UInt8,
  rain_mm Float64,
  temperature_c Float64,
  promotion_currentweek UInt8,
  promotion_lastweek UInt8,
  issued_at DateTime('UTC'),
  source LowCardinality(String)
) ENGINE = MergeTree ORDER BY (store, product, sale_date);

-- The Bread Basket (Kaggle akashdeepkuila/bakery): one bakery in Edinburgh, one row per item
-- sold, no quantity and no price, 2016-01-11 -> 2017-12-03. For basket analysis only.
CREATE TABLE IF NOT EXISTS basket_transactions (
  source_row UInt32,
  transaction_no UInt32,
  item LowCardinality(String),
  sold_at DateTime('UTC'),
  issued_at DateTime('UTC'),
  daypart LowCardinality(String),
  day_type LowCardinality(String),
  source LowCardinality(String)
) ENGINE = MergeTree ORDER BY (sold_at, transaction_no, source_row);

-- Corporacion Favorita "Store Sales" (Kaggle competition, Hugging Face mirror), BREAD/BAKERY
-- family only: 54 Ecuadorian supermarkets, daily, 2013-01-01 -> 2017-08-15.
-- `sales` can be fractional (items sold by weight).
CREATE TABLE IF NOT EXISTS favorita_bakery_daily (
  sale_date Date,
  store_nbr UInt16,
  city LowCardinality(String),
  state LowCardinality(String),
  store_type LowCardinality(String),
  store_cluster UInt16,
  sales Float64,
  onpromotion UInt32,
  issued_at DateTime('UTC'),
  source LowCardinality(String)
) ENGINE = MergeTree ORDER BY (store_nbr, sale_date);

-- Favorita holidays and events (Ecuador). The source does not say when each was announced, so
-- issued_at is local midnight starting the holiday: never earlier than the day itself.
CREATE TABLE IF NOT EXISTS favorita_holidays (
  holiday_date Date,
  type LowCardinality(String),
  locale LowCardinality(String),
  locale_name LowCardinality(String),
  description String,
  transferred UInt8,
  issued_at DateTime('UTC'),
  source LowCardinality(String)
) ENGINE = MergeTree ORDER BY (holiday_date, description);
