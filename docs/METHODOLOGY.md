# Methodology

Pre-registered definitions. Written **before** any backtest result was looked at,
so the report cannot be tuned into significance after the fact. Changing anything
here requires a new dated section, not an edit.

The constants named below live in `src/ration/config.py`, which is the single
source of truth. This file explains them; it does not redefine them.

---

## 1. Time conventions

All timestamps are **UTC**.

| Concept | Definition |
|---|---|
| `week_start` | The Monday that begins a trading week, as a `date`. |
| `issued_at` | Monday of that same week at **06:00 UTC**. A row for week *W* becomes knowable at `issued_at(W)`. |
| Decision instant | The `issued_at` of the week being decided. A decision may use any row with `issued_at <= decision instant` — equality is allowed. |

**Consumption lag.** A purchase decided in week *W* arrives at week
`W + CONSUMPTION_LAG_WEEKS`, with `CONSUMPTION_LAG_WEEKS = 1`. It therefore
covers the demand of week *W+1*. The constant is imported everywhere; no module
redefines it.

## 2. Anti-leakage rule (rule #1)

> A decision taken at time *T* may only use data with `issued_at <= T`.

Enforced in three independent ways:

1. `TruthStore.view(as_of)` filters on `issued_at <= as_of` and raises
   `LeakageError` if `as_of` exceeds the harness cursor.
2. Every `WeekContext` carries a `history` frame whose newest `issued_at` is at or
   before `ctx.as_of`.
3. `tests/test_no_leakage.py` asserts both, rebuilds the meter week by week so a
   single leaky week cannot hide behind a clean one, and statically checks that the
   strategy module has no route to `TruthStore.realised`.

Forecasters receive `issued_at` and are tested to produce identical output whether
they are handed the full market or only the rows published at or before it.

## 3. Price episode

A **price episode** is a week whose purchase price sits **more than 8 %** above its
own trailing **4-week mean**:

```
price(w) / mean(price[w-4 : w]) - 1 > 0.08
```

Counted, not modelled: it says how many moments existed in which buying early
could have paid off, so a flat result can be read as "little happened" rather than
"the strategy failed". Episodes are counted **inside the measured window**, not over
the whole history.

`EPISODE_THRESHOLD = 0.08`, `EPISODE_TRAILING_WEEKS = 4`.

## 4. Forecast metrics

Compared per product and per model, over every origin week and horizon step with a
known outcome:

- **MAE** on the P50.
- **Pinball loss** at q = 0.1, 0.5, 0.9.
- **P10-P90 coverage**: the share of outcomes inside the interval. A nominal 80 %
  interval that covers far less is overconfident; far more is underconfident.

Predictions are produced by `ForecastClient.forecast(product, variable, issued_at,
horizon_weeks)` and scored in `forecast/evaluate.py`. The oracle stub
(`StubForecastClient`, truth plus seeded noise) is a **quality ceiling**, never a
result to report as a model.

## 5. Prescription metrics

Per strategy, per product, and pooled:

| Metric | Definition |
|---|---|
| **€/kg sold** | Total spend ÷ total kilos sold. A ratio of sums, not a mean of ratios. |
| **Fill rate** | kg sold ÷ kg demanded. |
| **Waste rate** | kg wasted ÷ kg received. |
| **kg short** | Demand that could not be served (stockout). |
| **max stock** | Highest stock level reached during the replay. |

**Cost attribution.** A purchase is *billed* at the price of the week the order is
placed and *counted* against the measured window when the week it covers falls
inside it.

## 6. Statistics

- **Bootstrap CI** on €/kg: 1000 resamples of weeks with replacement, percentile
  interval, `seed = SEED`. Weeks are resampled rather than products so the coupling
  between spend and volume within a week is preserved.
- **Paired difference** vs `BuyAsNeeded`: the same resampled weeks on both sides,
  since both strategies faced the same prices and demand. An interval containing 0
  means **no established difference** — the report says so and does not claim one.
- **Placebo p-value**: one-sided, `P(placebo €/kg <= pipeline €/kg)`. Lower €/kg is
  better, so a small value is the favourable direction. Direction is stated in code
  so the report cannot invert it.
- **Placebo distribution**: 1000 seeded draws of `PlaceboStrategy`, each moving
  orders 0-2 weeks later.

## 7. Slices

| Slice | Weeks | Used for |
|---|---|---|
| train | 0-103 (years 1-2) | nothing is measured; exists so baselines have history |
| validation | 104-129 (first half of year 3) | **the only slice `make backtest` reports on** |
| blind | 130-155 (last six months) | sealed behind `BLIND=1`, opened once |

`run_blind_test()` raises `PermissionError` unless `BLIND=1` is set. The guard is a
test, not a convention.

## 8. Strategies

| Strategy | Rule |
|---|---|
| `BuyAsNeeded` | Buy the forecast demand of `W + lag` at the current price. The shopkeeper default. |
| `SeasonalNaiveBuyer` | Buy what sold in the same week one year earlier. |
| `AlwaysEarly` | Buy the demand of `W + lag + 1`, i.e. one week further ahead. |
| `PipelineStrategy` | If P50 price rises **> 8 %** over **4 weeks** and `shelf_life_days >= 28`, buy **25 %** of the need early, crediting that volume against the week it covers. |
| `PlaceboStrategy` | Pipeline's volumes, timing shifted 0-2 weeks later, seeded. The null hypothesis. |

The pipeline thresholds were fixed here before any result was inspected. They are
not to be tuned against validation numbers.

## 9. What is synthetic

`make synth` generates **synthetic** data, seeded at `SEED`, for three products
(strawberries, leeks, flour) over 36 months. It is labelled synthetic in the report
header and the honesty section. Results validate the **engine**, not the business:
a strategy ranking on real prices may differ.

## 10. Not claimed

- No significance where a bootstrap interval contains 0.
- No forecast-quality claim from the oracle stub.
- No claim that Metro prices or the merchant Excel behave as the generator does.
- No holding cost beyond waste, no shared cash or capacity across products, no
  demand response to price.
