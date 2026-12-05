# Timestral API — usage guide

Timestral (`mistralai/Timestral-209M`) is the zero-shot forecasting model behind RATION.
The team hosts it as an HTTP API. This guide covers the three ways to call it, from the
most integrated to the rawest.

| Need | Use |
|---|---|
| Forecast a product inside the pipeline, backtest or an agent | [`TimestralForecastClient`](#1-in-the-pipeline-timestralforecastclient) |
| Forecast any list of numbers from Python | [`forecast_series`](#2-one-raw-series-forecast_series) |
| Call it from curl or another language | [the HTTP API](#3-http-api) |

Source: `src/ration/forecast/timestral.py`. Event calendar: `src/ration/events.py`.

---

## Where the API lives

| | |
|---|---|
| Public URL | `https://timestral.soqabee.fr` |
| On the API's own VM | `http://localhost:8000` |
| Authentication | none |
| Interactive docs | `https://timestral.soqabee.fr/docs` |
| Typical latency | about 0.5 s per call |

The Python client tries `http://localhost:8000` first, for when RATION runs on the same machine
as the API, then the public URL. To change that, set `TIMESTRAL_BASE_URL` in `.env`. It accepts
a comma-separated list, tried in order:

```dotenv
TIMESTRAL_BASE_URL="http://localhost:8000,https://timestral.soqabee.fr"
TIMESTRAL_TIMEOUT_S=60
```

Check that it answers:

```bash
make check        # runs a real test forecast against Timestral, plus the other services
```

---

## 1. In the pipeline: `TimestralForecastClient`

It implements the same `ForecastClient` interface as the baselines (`PersistenceClient`,
`SeasonalNaiveClient`), so it replaces them with no other change to the engine or the agents.

```python
import pandas as pd
from ration.forecast.timestral import TimestralForecastClient

client = TimestralForecastClient(history)                      # with the event calendar
# client = TimestralForecastClient(history, use_events=False)  # without it

forecast = client.forecast(
    product="flour",
    variable="demand_kg",                              # or "purchase_price_eur"
    issued_at=pd.Timestamp("2025-12-01", tz="UTC"),    # decision instant, must be UTC-aware
    horizon_weeks=8,
)
```

Returns one row per forecast week, oldest first:

| target_week | p10 | p50 | p90 |
|---|---|---|---|
| 2025-12-08 | 37.8 | 46.0 | 55.7 |
| … | … | … | … |

### Input: `history`

A weekly DataFrame with these columns, one row per product and week:

| Column | Meaning |
|---|---|
| `product` | product name |
| `week_start` | Monday of the week |
| `issued_at` | when the row became known (UTC). This is what anti-leakage checks |
| `demand_kg` | value used for `variable="demand_kg"` |
| `price_eur` | value used for `variable="purchase_price_eur"` |

The variable-to-column mapping lives in `ration.config` (`VARIABLES`, `TRUTH_COLUMNS`).
To forecast another series, such as baguettes sold in units, add it there.

### What the client does for you

- **Anti-leakage:** only rows with `issued_at <= issued_at of the decision` are sent. A test
  checks the request body itself (`tests/test_timestral.py`).
- **Missing weeks:** they are sent as gaps (`null`). Timestral handles gaps natively.
- **Events:** with `use_events=True` (the default), the bakery calendar is sent as known
  covariates over the history and the forecast weeks (see [Event covariates](#event-covariates)).
- **Names:** the client is named `timestral_events` with the calendar and `timestral` without
  it, so a backtest can report both side by side.
- **Tracing:** when called inside `agent_trace(...)`, each call shows up in Langfuse as a
  `timestral.forecast` tool observation, with `model_size` set to `209M`.

```python
from ration.observability.tracing import agent_trace, flush

with agent_trace("yield_agent", session_id=run_id):
    forecast = client.forecast("flour", "demand_kg", as_of, 8)   # traced
flush()
```

---

## 2. One raw series: `forecast_series`

Use it for tests, or for a series that is not in the `history` format.

```python
from ration.forecast.timestral import forecast_series

r = forecast_series([300, 320, None, 330, 340], prediction_length=4)

r.median            # [p50 week 1, ..., p50 week 4]
r.quantile(0.1)     # P10 path
r.quantile(0.9)     # P90 path
r.quantile_levels   # (0.01, 0.05, 0.1, ..., 0.95, 0.99): 21 levels
```

With covariates, give one row per indicator. Each row needs `len(values) + prediction_length`
values:

```python
values = [300, 320, 310, 330, 340]                      # T = 5
flags  = [[0, 0, 0, 0, 0,   0, 1, 0, 0]]                # T + 4 = 9: event in forecast week 2
r = forecast_series(values, 4, known_covariates=flags)
```

Rules:

- at least 2 points;
- `None` marks a missing value;
- anti-leakage is your responsibility here: pass only values known at decision time.

---

## 3. HTTP API

### `GET /health`

```json
{"status": "ok", "model": "mistralai/Timestral-209M"}
```

### `POST /forecast`

Request:

```json
{
  "values": [300, 320, null, 330, 340],
  "prediction_length": 4,
  "known_covariates": [[0, 0, 0, 0, 0, 0, 1, 0, 0]]
}
```

| Field | Type | Rules |
|---|---|---|
| `values` | `[float \| null]` or `[[float \| null]]` | one series `(T)`, or a batch of independent series of equal length `(B, T)`. T ≥ 2, at most 32 768 points |
| `prediction_length` | int | 1 to 4096 |
| `known_covariates` | `[[float]]`, optional | `(C, T + prediction_length)`: one row per covariate, covering history and horizon. The same rows apply to every series of a batch |

Response:

```json
{
  "quantile_levels": [0.01, 0.05, 0.1, ..., 0.9, 0.95, 0.99],
  "median":    [[338.1, 313.3, 322.3, 361.6]],
  "quantiles": [[[335.2, ..., 340.4], ...]]
}
```

| Field | Shape |
|---|---|
| `quantile_levels` | 21 levels |
| `median` | `[series][step]` |
| `quantiles` | `[series][step][level]`. P10 is index 2 and P90 is index 18 of the level list |

A single series still comes back wrapped: `median[0]` is its forecast.

Example:

```bash
curl -s -X POST https://timestral.soqabee.fr/forecast \
  -H 'Content-Type: application/json' \
  -d '{"values": [[300,320,310,330],[10,11,12,13]], "prediction_length": 2}'
```

### Errors

| Status | When |
|---|---|
| 422 | invalid shape: fewer than 2 points, series of different lengths in a batch, wrong covariate length, all values null, out-of-range `prediction_length` |
| 500 | unexpected server error. Check `journalctl -u timestral` on the VM |

The Python client turns non-200 answers into `TimestralError("HTTP <status>: <body>")`, and
raises `ValueError` before calling when the input is obviously wrong.

---

## Event covariates

`ration.events` builds weekly covariates from a French bakery calendar. Every date in it can be
computed in advance, so using them for future weeks is not leakage.

| Covariate | Week flagged when it overlaps |
|---|---|
| `galette_season` | 1–31 January |
| `chandeleur` | 2 February |
| `easter` | holy week, up to Easter Sunday |
| `mothers_day` | the 7 days up to French Mother's Day (moved to June when it falls on Pentecost) |
| `christmas` | 18–25 December |
| `new_year_eve` | 26–31 December |
| `public_holidays` | the **number** of French public holidays in the week (0, 1, 2…) |

```python
from datetime import date
from ration.events import weekly_event_features, events_in_horizon

weekly_event_features([date(2025, 12, 22), date(2025, 12, 29)])
# week_start  galette_season  chandeleur  easter  mothers_day  christmas  new_year_eve  public_holidays
# 2025-12-22  0.0             0.0         0.0     0.0          1.0        1.0           1.0
# 2025-12-29  1.0             0.0         0.0     0.0          0.0        1.0           1.0

events_in_horizon(date(2025, 12, 1), 8)   # events in the next 8 weeks, for agent prompts
```

Not included yet: school holidays and the August closure, which need outside data or the
merchant's own dates. Event windows are editable in `EVENT_WINDOWS`. The choices are logged in
`docs/DECISIONS.md`.

---

## Good to know

- **Zero-shot model:** no training on our data. The history you send is the only context.
- **Clipping at 0:** for a history with no negative values, forecasts are clipped at 0.
- **Batches:** one call with `B` series is cheaper than `B` calls. The Python client currently
  sends one series per call, which is enough at about 0.5 s each.
- **Server:** `timestral.service` (uvicorn, 1 worker) on the `dev-timestral` VM, listening on
  `0.0.0.0:8000`, library `timestral` 1.0.0, CPU only. The pre-extension code is backed up at
  `/opt/timestral/app.py.bak-20261205`.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `TimestralError: no Timestral API reachable` | neither URL answers `/health`. Check the VM, or set `TIMESTRAL_BASE_URL` |
| `ValueError: issued_at must be timezone-aware` | pass `pd.Timestamp(..., tz="UTC")` |
| `ValueError: no history for 'x' at or before ...` | no row for this product with `issued_at <= decision` |
| `ValueError: each covariate row needs N values` | covariate rows must be `T + prediction_length` long |
| `ValueError: unknown variable` | add the variable to `VARIABLES` / `TRUTH_COLUMNS` in `ration.config` |
