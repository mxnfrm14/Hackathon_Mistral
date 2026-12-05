"""Cost and saving arithmetic on a purchase plan.

These four functions are the public surface the economics sub-agent calls. They
are pure: no frames are mutated, nothing is read from disk, and the same inputs
always give the same number. That matters because a saving figure quoted in a
report has to be reproducible by someone who did not run the backtest.

Three conventions, documented here because they are assumptions a reader should
be able to challenge:

**Weeks are offsets, not dates.** A plan is ``[(week, kg)]`` where ``week`` is
the number of weeks after the decision instant: 0 is "buy now for this week".
The forecast frame is matched on ``target_week`` when dates are available and on
the row order when they are not.

**A purchase is paid at the price of its own week.** ``plan_cost`` prices each
line at the P50 of the week it buys in, which is what the shop actually pays.
It is not the price of the week the goods are consumed.

**Carrying cost is simple interest on the tied-up value.** ``r = 8 %`` a year on
``kg * price * weeks_held / 52``. The rate is an assumption about the merchant's
cost of capital and storage, declared in ``docs/METHODOLOGY.md``, not measured.
It exists so that "buy early" is not free by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Annual carrying rate. Declared in METHODOLOGY.md; 8 % is a conservative
# retail-typical cost of capital plus storage.
ANNUAL_CARRYING_RATE = 0.08

# A plan line is (week_offset, kilograms).
Plan = list[tuple[int, float]]


def _p50_by_week(forecasts: pd.DataFrame) -> np.ndarray:
    """P50 price per week offset, from a forecast frame.

    Accepts a frame with a ``p50`` column and either a ``target_week`` column or
    nothing else: without dates the row order is the horizon order, which is how
    every client in this module emits it.
    """
    if "p50" not in forecasts.columns:
        raise ValueError(f"forecasts missing 'p50'; got {list(forecasts.columns)}")
    values = forecasts["p50"].to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError("cannot price a plan against an empty forecast")
    if "variable" in forecasts.columns:
        unique = set(forecasts["variable"].astype(str))
        if len(unique) > 1:
            raise ValueError(
                f"forecasts mix variables {sorted(unique)}; price a plan with "
                "purchase_price_eur only"
            )
    return values


def _price_at(prices: np.ndarray, week: int) -> float:
    """P50 at a week offset, clamped to the last known horizon."""
    if week < 0:
        raise ValueError(f"week offset must be >= 0, got {week}")
    index = min(int(week), prices.size - 1)
    return float(prices[index])


def plan_cost(plan: Plan, forecasts: pd.DataFrame) -> float:
    """Total purchase cost of a plan: ``sum(kg * p50 price of that week)``.

    Parameters
    ----------
    plan:
        ``[(week_offset, kg)]``. Offsets beyond the forecast horizon are priced
        at the last available week rather than dropped, so a plan that reaches
        past the forecast is over-charged visibly instead of silently shortened.
    forecasts:
        A price forecast frame carrying ``p50``.

    Returns
    -------
    The cost in euros. Zero for an empty plan.
    """
    if not plan:
        return 0.0
    prices = _p50_by_week(forecasts)
    total = 0.0
    for week, kg in plan:
        if kg < 0.0:
            raise ValueError(f"plan has negative kilograms ({kg}) at week {week}")
        total += float(kg) * _price_at(prices, week)
    return float(total)


def expected_saving(
    plan: Plan,
    forecasts: pd.DataFrame,
    spot_prices: np.ndarray | list[float] | pd.Series,
) -> tuple[float, float, float]:
    """Saving against the spot price, at P10, P50 and P90, net of carrying cost.

    ``saving = sum(kg * (spot_price - p_q)) - carrying_cost``

    One number per quantile rather than one number with an interval: the point is
    to show how the decision looks if prices land low, central or high, and a
    single "expected saving" hides that the P10 case can be a loss.

    ``spot_prices`` is the price a week is expected to cost if nothing is bought
    early — typically the current price extended flat, or the P50 of a spot
    forecast. It is indexed by week offset like the plan.
    """
    if not plan:
        return (0.0, 0.0, 0.0)
    spots = np.asarray(spot_prices, dtype=float).reshape(-1)
    if spots.size == 0:
        raise ValueError("spot_prices is empty")

    carry = carrying_cost(plan, forecasts)

    savings = []
    for quantile_column in ("p10", "p50", "p90"):
        if quantile_column not in forecasts.columns:
            raise ValueError(
                f"forecasts missing {quantile_column!r}; expected p10, p50 and p90"
            )
        quantile_prices = forecasts[quantile_column].to_numpy(dtype=float)
        gross = 0.0
        for week, kg in plan:
            if kg < 0.0:
                raise ValueError(f"plan has negative kilograms ({kg}) at week {week}")
            index = min(int(week), quantile_prices.size - 1)
            spot = float(spots[min(int(week), spots.size - 1)])
            gross += float(kg) * (spot - float(quantile_prices[index]))
        savings.append(float(gross - carry))
    return (savings[0], savings[1], savings[2])


def carrying_cost(
    plan: Plan,
    forecasts: pd.DataFrame,
    annual_rate: float = ANNUAL_CARRYING_RATE,
) -> float:
    """Cost of holding early-bought stock: ``r * sum(kg * price * weeks) / 52``.

    ``weeks_held`` is the week offset of the line itself: buying at offset 4 to
    cover... some later week holds the goods from now until then, so the offset
    is the holding period. Buying at offset 0 carries nothing.
    """
    if not plan:
        return 0.0
    if annual_rate < 0.0:
        raise ValueError(f"annual_rate must be >= 0, got {annual_rate}")
    prices = _p50_by_week(forecasts)

    tied_up = 0.0
    for week, kg in plan:
        if kg < 0.0:
            raise ValueError(f"plan has negative kilograms ({kg}) at week {week}")
        tied_up += float(kg) * _price_at(prices, week) * float(week)
    return float(annual_rate * tied_up / 52.0)
