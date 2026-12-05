# Limits — what we do not claim

Short version of the honesty section of the report. If a number from this repo is
quoted anywhere, it comes with these caveats.

## The data is synthetic

Every backtest in this repository runs on **synthetic** data produced by
`src/ration/synth/generate_market.py` (`make synth`, seed `SEED = 42`).

- Three products: strawberries, leeks, flour. Chosen because they cover the three
  cases that matter — perishable and volatile, seasonal, and storable with
  promotions — not because they are the merchant's catalogue.
- The generator encodes our priors about seasonality, volatility and promo cadence.
  It is not calibrated on real prices.
- Results say the **engine** works and the strategies behave as designed on data
  with known structure. They do not say what the merchant should buy.

When real inputs exist, they replace the generator behind the same interfaces. No
number in the current report survives that substitution.

## Causality is not demonstrated

The backtest compares strategies on a **single historical path**. Prices and demand
are what they were; buying earlier does not change them.

- No counterfactual: we cannot observe what prices would have done had this
  merchant bought differently.
- No demand response to price or to availability beyond the weak correlation
  built into the generator.
- Overlapping windows and a small number of price episodes mean the bootstrap
  interval is often wide enough to contain 0. When it does, the report states **no
  established difference** and we do not claim an effect.

## Scope of the simulation

- **Three products**, independent. No shared cash budget, no shared storage
  capacity, no substitution between products.
- **No logistics**: no delivery lead time beyond `CONSUMPTION_LAG_WEEKS = 1`, no
  minimum order quantity, no supplier reliability, no transport cost.
- **No holding cost** other than waste. Stock that survives is free to keep.
- Capacity is a per-product constant, not a function of the shop.

## What the numbers are not

- Not a forecast of savings. The report gives €/kg, waste and stockout rates on the
  validation slice; extrapolating them to the merchant's annual spend is not
  supported.
- Not a model comparison. The oracle stub (`StubForecastClient`) is a **ceiling**,
  never a result: no forecast-quality claim is made here.
- Not the blind result unless explicitly stated. The sealed six-month slice is
  opened once, deliberately, and the report labels it.

## Operational caveats

- The Metro / Timestral clients are stubs with `TODO(starter-kit)` markers. No
  endpoint is invented, and nothing here has been run against the real API.
- The blind-test guard (`BLIND=1`) prevents accidental runs, not deliberate ones.
  It documents intent rather than enforcing discipline.
