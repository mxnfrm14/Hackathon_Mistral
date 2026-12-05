"""Statistics for the backtest report.

Three numbers decide whether a strategy is worth shipping:

* a bootstrap interval on euros per kilo sold, so a difference is not read off a
  single point estimate;
* a p-value against the placebo distribution, so "our timing rule helps" has to
  survive being compared with random timing;
* a table of weeks where the strategy did something, split by whether that
  something was useful.

All three are deliberately conservative. Lower cost per kilo is better
everywhere, and the p-value is one-sided in that direction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ration.config import BOOTSTRAP_RESAMPLES, SEED


@dataclass(frozen=True)
class Interval:
    """A point estimate with a percentile bootstrap interval."""

    point: float
    low: float
    high: float
    level: float = 0.95
    resamples: int = BOOTSTRAP_RESAMPLES

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}]"

    def excludes(self, value: float) -> bool:
        """True when ``value`` lies outside the interval."""
        return value < self.low or value > self.high


def cost_per_kg(cost_eur: np.ndarray, kg_sold: np.ndarray) -> float:
    """Total spend divided by total kilos sold."""
    cost_eur = np.asarray(cost_eur, dtype=float)
    kg_sold = np.asarray(kg_sold, dtype=float)
    total = float(kg_sold.sum())
    if total <= 0.0:
        return float("inf")
    return float(cost_eur.sum() / total)


def _ratio_from_sums(cost_eur: np.ndarray, kg_sold: np.ndarray) -> np.ndarray:
    total_kg = kg_sold.sum(axis=1)
    total_cost = cost_eur.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_kg = np.where(total_kg > 0.0, total_kg, 1.0)
        ratio = np.where(total_kg > 0.0, total_cost / safe_kg, np.inf)
    return ratio


def bootstrap_cost_per_kg(
    cost_eur: np.ndarray,
    kg_sold: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    level: float = 0.95,
) -> Interval:
    """Percentile bootstrap interval for euros per kilo.

    Weeks are resampled with replacement, which keeps the weekly coupling
    between spend and volume intact: a week that bought a lot and sold little
    moves both numbers together, as it should.
    """
    cost_eur = np.asarray(cost_eur, dtype=float)
    kg_sold = np.asarray(kg_sold, dtype=float)
    if cost_eur.shape != kg_sold.shape:
        raise ValueError(f"shape mismatch: {cost_eur.shape} vs {kg_sold.shape}")
    if cost_eur.size == 0:
        raise ValueError("cannot bootstrap an empty sample")
    if resamples < 1:
        raise ValueError(f"resamples must be >= 1, got {resamples}")

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, cost_eur.size, size=(resamples, cost_eur.size))
    ratios = _ratio_from_sums(cost_eur[draws], kg_sold[draws])
    ratios = ratios[np.isfinite(ratios)]
    if ratios.size == 0:
        raise ValueError("no bootstrap resample sold anything")

    tail = (1.0 - level) / 2.0
    return Interval(
        point=cost_per_kg(cost_eur, kg_sold),
        low=float(np.quantile(ratios, tail)),
        high=float(np.quantile(ratios, 1.0 - tail)),
        level=level,
        resamples=resamples,
    )


def bootstrap_difference(
    strategy_cost: np.ndarray,
    strategy_kg: np.ndarray,
    baseline_cost: np.ndarray,
    baseline_kg: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    level: float = 0.95,
) -> Interval:
    """Paired bootstrap interval for the €/kg difference strategy - baseline.

    The same resampled weeks are used on both sides, which is the right pairing:
    both strategies faced the same prices and the same demand in a given week.
    """
    arrays = [
        np.asarray(values, dtype=float)
        for values in (strategy_cost, strategy_kg, baseline_cost, baseline_kg)
    ]
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("all four arrays must share a shape")

    rng = np.random.default_rng(seed)
    n = arrays[0].size
    draws = rng.integers(0, n, size=(resamples, n))
    delta = _ratio_from_sums(arrays[0][draws], arrays[1][draws]) - _ratio_from_sums(
        arrays[2][draws], arrays[3][draws]
    )
    delta = delta[np.isfinite(delta)]
    if delta.size == 0:
        raise ValueError("no bootstrap resample produced a finite difference")

    tail = (1.0 - level) / 2.0
    return Interval(
        point=cost_per_kg(arrays[0], arrays[1]) - cost_per_kg(arrays[2], arrays[3]),
        low=float(np.quantile(delta, tail)),
        high=float(np.quantile(delta, 1.0 - tail)),
        level=level,
        resamples=resamples,
    )


def placebo_p_value(strategy_cost_per_kg: float, placebo_cost_per_kg: np.ndarray) -> float:
    """One-sided p-value: P(placebo is at least as cheap as the strategy).

    Lower cost per kilo is better, so the hypothesis under test is "our rule is
    cheaper than random timing". A small value means random timing rarely does
    that well, which is evidence the rule is doing something.

    A common mistake is to compute ``P(placebo > strategy)`` and call the small
    number significant. It is the other way round, and the direction is stated
    here so the report cannot get it wrong.
    """
    placebo = np.asarray(placebo_cost_per_kg, dtype=float)
    placebo = placebo[np.isfinite(placebo)]
    if placebo.size == 0:
        raise ValueError("no finite placebo draws")
    if not np.isfinite(strategy_cost_per_kg):
        return 1.0
    return float(np.mean(placebo <= strategy_cost_per_kg))


def action_table(
    strategy_purchases: Mapping[int, float],
    baseline_purchases: Mapping[int, float],
    prices: Sequence[float],
    lag_weeks: int,
    lookahead_weeks: int,
    tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Weeks where a strategy bought more early than the baseline, and whether
    buying early was the cheaper choice.

    The classifier is defined for the buy-early family, where the only deviation
    from ``BuyAsNeeded`` is ordering part of a later week's need now. In that
    case:

    * **acted** — this week's order is larger than the baseline's;
    * **useful** — the price now is below the price of the week the extra
      quantity was meant to cover, i.e. the bet paid off.

    Anything else is counted as an action that did not help, which is the
    unflattering direction on purpose.
    """
    weeks = sorted(
        {week for week, kg in strategy_purchases.items() if kg > 0.0}
        | {week for week, kg in baseline_purchases.items() if kg > 0.0}
    )
    rows = []
    for week in weeks:
        extra = strategy_purchases.get(week, 0.0) - baseline_purchases.get(week, 0.0)
        acted = extra > tolerance
        if not acted:
            continue

        covered = week + lag_weeks + lookahead_weeks
        now_price = prices[week] if 0 <= week < len(prices) else float("nan")
        later_price = prices[covered] if 0 <= covered < len(prices) else float("nan")
        useful = bool(
            np.isfinite(now_price) and np.isfinite(later_price) and now_price < later_price
        )
        rows.append(
            {
                "week": week,
                "extra_kg": float(extra),
                "price_now": float(now_price),
                "price_later": float(later_price),
                "acted": True,
                "useful": useful,
            }
        )
    return pd.DataFrame(rows)


def confusion_counts(acted: pd.Series, useful: pd.Series) -> dict[str, int]:
    """Split action/outcome pairs into the four cells of the 2x2 table."""
    acted = acted.astype(bool)
    useful = useful.astype(bool)
    return {
        "acted_useful": int((acted & useful).sum()),
        "acted_useless": int((acted & ~useful).sum()),
        "idle_useful": int((~acted & useful).sum()),
        "idle_useless": int((~acted & ~useful).sum()),
    }


def summarise_placebo(
    seed_cost_per_kg: Sequence[float],
) -> tuple[float, float, float]:
    """Mean, 5th and 95th percentile of the placebo €/kg distribution."""
    values = np.asarray(seed_cost_per_kg, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("no finite placebo draws")
    return (
        float(np.mean(values)),
        float(np.quantile(values, 0.05)),
        float(np.quantile(values, 0.95)),
    )
