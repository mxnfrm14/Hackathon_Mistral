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

---

## 11. Forecast module — pre-registered definitions (2026-12-05)

Added with the `forecast/` module. Everything below was fixed **before** the
forecast report was generated, for the same reason as the sections above.

### 11.1 Horizon

Forecasts cover **8 weeks**, h = 1..8, one row per horizon step. A client asked
for `horizon_weeks = 8` returns exactly 8 rows, ordered by `target_week`. The
horizon is a parameter with a default, never a hard-coded constant inside a
model.

### 11.2 The forecast contract

Nine columns, exactly, in this order: `product, variable, issued_at,
target_week, source, model_size, p10, p50, p90`.

- `source` is one of `timestral`, `persistence`, `seasonal_naive`, `spot`, `stub`.
  Any other value is rejected, so a renamed model cannot enter the report
  pretending to be another.
- `p10 <= p50 <= p90` is enforced on every row, for every model and every
  method. A transport that emits crossed quantiles is repaired, not trusted.
- Prices and demands are floored at `POSITIVITY_FLOOR`; a negative price forecast
  is a bug, not a scenario.

### 11.3 Quantile method

`QUANTILE_METHOD` selects one of two methods, default **`residuals`**:

- **`native`** — the model emits its own quantiles. Used verbatim, and the fact
  is recorded in `docs/DECISIONS.md`. Only available when the model actually
  returns them; otherwise the residuals path runs. **Timestral is on this path**:
  its API serves 21 quantile levels, so the main model's band is native and is
  not recalibrated. The baselines are on `residuals`, because they emit a point
  estimate and a spread rather than a band.
- **`residuals`** — empirical calibration, and the pre-registered default. For
  each horizon `h` the error of the median is collected over a rolling-origin
  backtest, `e_h = y - y_hat(50)`, and every quantile is

  ```
  P_q(h) = y_hat(50) + F_h^{-1}(q)
  ```

  where `F_h^{-1}` is the empirical quantile of the errors at that horizon.
  The **P50 is bias-corrected too**: it is `y_hat(50) + F_h^{-1}(0.5)`, not the
  raw model output.

The **gaussian `sigma`-only band is forbidden.** Food prices have asymmetric
tails — a promotion clips the downside, a shortage does not clip the upside — and
a symmetric band around a median states a symmetry that the data contradicts.

Fallback ladder when a horizon has too few errors (`MIN_RESIDUAL_SAMPLES = 12`):
the series' own naive h-step errors, then pooled horizons, then a band flagged
`degraded`. Degradation is visible in the report, never silent.

**Calibration window.** Errors are collected on every week **before the blind
window** — train and validation together — with a rolling origin every
`RECALIBRATION_MONTHS = 2`. This is a documented deviation from "validation
only": a 26-week validation slice with an 8-week horizon yields 2 origins, and
the 10th percentile of 2 points is the minimum of 2 points, so a validation-only
calibrator produced zero usable distributions. Widening the fitting window is
the smallest change that yields a real empirical distribution. **Scoring and
verdicts remain validation-only**; only the error bank is wider.

### 11.4 Carrying cost

`r = 8 %` per year, simple interest:

```
carrying_cost = r * sum(kg * price * weeks_held) / 52
```

`r` is an assumption about the merchant's cost of capital and storage, not a
measurement. It exists so that "buy early" is not free by construction. Declared
here before being used in any saving figure.

Saving is reported at three quantiles rather than as one number:

```
saving(q) = sum(kg * (spot_price - P_q)) - carrying_cost
```

so the P10 case can be shown to be a loss when it is one.

### 11.5 Price episode

Unchanged from §3: a week whose purchase price is more than **8 %** above its own
trailing **4-week mean**. The forecast module's job is to make those episodes
*visible in advance* — a forecast is judged on whether its P50 rises above that
threshold before the price does, which is the only thing a buyer can act on.

### 11.6 Scoring window and the sealing rule

| Slice | Weeks | Forecast use |
|---|---|---|
| train | 0-103 | fitting, and the error bank |
| validation | 104-129 | **the only slice scored in `reports/forecast_quality.md`** |
| blind | 130-155 | sealed; metrics refused unless `BLIND=1` |

`BLIND=1` is the only thing that unseals the blind window, and `BLIND=true` (or
any other spelling) does **not** — the guard accepts the exact string `1`
because a typo must fail closed.

### 11.7 Verdict of validity

The main model is compared to `seasonal_naive` on pinball loss per product and
variable, and the result is one of three pre-registered labels:

| Verdict | Condition |
|---|---|
| **STRONG** | The main model beats `seasonal_naive` on **every** product × variable series. |
| **WEAK** | It beats it on **at least one** series but not all. |
| **NONE** | It beats `seasonal_naive` on **no** series, or does not score at all. |

A tie counts as **not beating**: a model that merely matches a seasonal-naive has
not earned its complexity. Coverage is reported next to the verdict but is **not**
part of it — a well-calibrated but inaccurate model must not pass.

**The oracle stub cannot earn a verdict.** `StubForecastClient` reads the
generator's future and adds noise, so any label it receives describes the noise
level, not a model. When the stub is the main model the report says so in the
header and the verdict is not a forecast-quality claim.
