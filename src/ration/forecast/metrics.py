"""Pre-registered metrics, and the guard that keeps the blind window blind.

The formulas are fixed before any number is looked at, and they are fixed in one
place. The primitives live in :mod:`ration.forecast.evaluate` — ``mae``,
``pinball_loss``, ``interval_coverage`` — because the engine's scoring already
uses them; this module groups them by horizon, decides the verdict, and enforces
the split rules. Re-implementing the formulas here would risk the two copies
drifting apart, which is exactly the failure a pre-registration is meant to
prevent.

Three definitions come straight from the brief and are not negotiable:

MAE
    ``mean(|y - p50|)``, per product and per horizon.

Pinball loss
    ``L_q(e) = max(q * e, (q - 1) * e)`` for ``q`` in ``{0.1, 0.5, 0.9}``.
    This is the proper scoring rule for a quantile; the three are summed into
    ``pinball_total`` for comparing models, because a model can win on the
    median and lose on the tails.

Coverage
    Share of realisations inside ``[p10, p90]``. Target ``≈ 0.80``.

Splits mirror ``ration.backtest.run.make_slices``: two years of train, half a
year of validation, the last six months blind. They are re-derived here rather
than imported because the forecast module must not depend on the engine — the
engine depends on it. The constants are the contract, not the import.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ration.forecast.base import QUANTILES
from ration.forecast.evaluate import interval_coverage, mae, pinball_loss

# Same cut points as the backtest harness. Kept in step by the test that asserts
# the two agree on the generated market.
WEEKS_PER_YEAR = 52
TRAIN_YEARS = 2
VALIDATION_HALF_YEAR_WEEKS = WEEKS_PER_YEAR // 2

# Set to "1" to allow reading the blind window. Anything else keeps it sealed.
BLIND_ENV_VAR = "BLIND"

# Coverage target for an 80 % interval.
TARGET_COVERAGE = 0.80

# The five quantile columns, and their names in a report.
QUANTILE_COLUMNS = tuple(f"p{int(round(q * 100))}" for q in QUANTILES)

# Columns a scored frame must carry to be measurable here.
SCORED_COLUMNS = (
    "model",
    "product",
    "variable",
    "horizon_weeks",
    "actual",
    "p10",
    "p50",
    "p90",
)


class BlindWindowSealed(RuntimeError):
    """A metric was requested on the blind window without ``BLIND=1``."""


def blind_allowed() -> bool:
    """Whether the blind window may be scored in this process."""
    return os.environ.get(BLIND_ENV_VAR) == "1"


def assert_blind_allowed(context: str) -> None:
    """Raise unless ``BLIND=1``: the one gate in front of the last six months."""
    if not blind_allowed():
        raise BlindWindowSealed(
            f"{context} touches the blind window (the last six months). Set "
            f"{BLIND_ENV_VAR}=1 to unseal it, and only once the validation "
            "numbers are frozen."
        )


def make_slices(n_weeks: int) -> dict[str, tuple[int, int]]:
    """train / validation / blind as ``[start, stop)`` week indices.

    Mirrors ``ration.backtest.run.make_slices``. Raises on a history too short to
    cut in three, because a run on 18 months would silently measure the
    validation window against itself.
    """
    train_stop = TRAIN_YEARS * WEEKS_PER_YEAR
    validation_stop = train_stop + VALIDATION_HALF_YEAR_WEEKS
    if n_weeks < validation_stop + 1:
        raise ValueError(
            f"need at least {validation_stop + 1} weeks for three slices, got {n_weeks}"
        )
    return {
        "train": (0, min(train_stop, n_weeks)),
        "validation": (train_stop, min(validation_stop, n_weeks)),
        "blind": (validation_stop, n_weeks),
    }


def blind_start_week(weeks: list) -> object | None:
    """The first week of the blind window, given a product's weekly grid."""
    slices = make_slices(len(weeks))
    start, stop = slices["blind"]
    if start >= stop or start >= len(weeks):
        return None
    return weeks[start]


def week_of_slice(weeks: list, name: str) -> tuple[object, object] | tuple[None, None]:
    """First and last week of a named slice, or ``(None, None)`` if empty."""
    slices = make_slices(len(weeks))
    start, stop = slices[name]
    if start >= len(weeks):
        return None, None
    return weeks[start], weeks[min(stop, len(weeks)) - 1]


def pinball_total(
    actual: np.ndarray, p10: np.ndarray, p50: np.ndarray, p90: np.ndarray
) -> float:
    """Sum of the pinball losses at q = 0.1, 0.5, 0.9.

    The single number to rank models on. Summing rather than averaging keeps it a
    proper score for the three quantiles together, which is what the brief asks
    models to be good at.
    """
    return (
        pinball_loss(actual, p10, 0.1)
        + pinball_loss(actual, p50, 0.5)
        + pinball_loss(actual, p90, 0.9)
    )


def _require_scored(scored: pd.DataFrame) -> None:
    missing = [c for c in SCORED_COLUMNS if c not in scored.columns]
    if missing:
        raise ValueError(f"scored frame missing columns {missing}")
    if scored.empty:
        raise ValueError("nothing to score")


def score_by_horizon(scored: pd.DataFrame) -> pd.DataFrame:
    """Per model × product × variable × horizon metrics.

    One row per combination, with ``mae``, the three pinball losses, their sum,
    ``coverage`` and ``n_scored``. This is the table that shows *where* a model
    fails: an average hides a model that is excellent at h = 1 and useless at
    h = 8, which is precisely the shape a bad forecast has.
    """
    _require_scored(scored)

    rows = []
    keys = ["model", "product", "variable", "horizon_weeks"]
    for key, group in scored.groupby(keys, sort=True):
        model, product, variable, horizon = key
        actual = group["actual"].to_numpy(dtype=float)
        p10 = group["p10"].to_numpy(dtype=float)
        p50 = group["p50"].to_numpy(dtype=float)
        p90 = group["p90"].to_numpy(dtype=float)
        rows.append(
            {
                "model": str(model),
                "product": str(product),
                "variable": str(variable),
                "horizon_weeks": int(horizon),
                "mae": mae(actual, p50),
                "pinball_p10": pinball_loss(actual, p10, 0.1),
                "pinball_p50": pinball_loss(actual, p50, 0.5),
                "pinball_p90": pinball_loss(actual, p90, 0.9),
                "pinball_total": pinball_total(actual, p10, p50, p90),
                "coverage": interval_coverage(actual, p10, p90),
                "n_scored": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def summarise_by_model(scored: pd.DataFrame) -> pd.DataFrame:
    """Average each model over horizons, per product and variable.

    The horizon average is unweighted: every horizon is a separate decision the
    model has to get right, so a model that is only accurate at h = 1 should not
    look good because most rows are short-horizon.
    """
    by_horizon = score_by_horizon(scored)
    grouped = by_horizon.groupby(["model", "product", "variable"], sort=True)
    out = grouped.agg(
        mae=("mae", "mean"),
        pinball_p10=("pinball_p10", "mean"),
        pinball_p50=("pinball_p50", "mean"),
        pinball_p90=("pinball_p90", "mean"),
        pinball_total=("pinball_total", "mean"),
        coverage=("coverage", "mean"),
        n_scored=("n_scored", "sum"),
    ).reset_index()
    return out


def coverage_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Coverage per product and horizon, against the 0.80 target.

    Separate from the scoreboard because coverage is not a ranking: it says
    whether the intervals mean what they claim, which no loss value tells you.
    """
    by_horizon = score_by_horizon(scored)
    out = (
        by_horizon.groupby(["product", "horizon_weeks"], sort=True)
        .agg(
            coverage=("coverage", "mean"),
            n_scored=("n_scored", "sum"),
        )
        .reset_index()
    )
    out["target"] = TARGET_COVERAGE
    out["gap"] = out["coverage"] - TARGET_COVERAGE
    return out


def verdict_by_product(
    scored: pd.DataFrame, *, main_model: str, reference: str = "seasonal_naive"
) -> pd.DataFrame:
    """Does the main model beat the reference on pinball, per product?

    Compares ``pinball_total`` averaged over horizons and both variables. Ties
    count as not beating: a model that only matches a seasonal-naive has not
    earned its complexity.
    """
    summary = summarise_by_model(scored)
    rows = []
    for (product, variable), group in summary.groupby(["product", "variable"], sort=True):
        scores = dict(zip(group["model"], group["pinball_total"], strict=True))
        if main_model not in scores:
            rows.append(
                {
                    "product": str(product),
                    "variable": str(variable),
                    "main_pinball": float("nan"),
                    "reference_pinball": scores.get(reference, float("nan")),
                    "verdict": "not scored",
                    "improvement_pct": float("nan"),
                }
            )
            continue
        reference_score = scores.get(reference, float("nan"))
        main_score = scores[main_model]
        if not np.isfinite(reference_score) or reference_score <= 0.0:
            verdict = "no reference"
            improvement = float("nan")
        else:
            improvement = 100.0 * (reference_score - main_score) / reference_score
            verdict = "beats" if main_score < reference_score else "does not beat"
        rows.append(
            {
                "product": str(product),
                "variable": str(variable),
                "main_pinball": float(main_score),
                "reference_pinball": float(reference_score),
                "verdict": verdict,
                "improvement_pct": float(improvement),
            }
        )
    return pd.DataFrame(rows)


def overall_verdict(verdicts: pd.DataFrame) -> str:
    """One line summarising whether the main model earns its place."""
    if verdicts.empty:
        return "no verdict: nothing was scored"
    counted = verdicts.loc[verdicts["verdict"].isin(["beats", "does not beat"])]
    if counted.empty:
        return "no verdict: the reference model did not score"
    wins = int((counted["verdict"] == "beats").sum())
    total = len(counted)
    if wins == total:
        return f"the main model beats seasonal_naive on all {total} series"
    if wins == 0:
        return f"the main model beats seasonal_naive on none of {total} series"
    return f"the main model beats seasonal_naive on {wins} of {total} series"


def drop_blind_rows(scored: pd.DataFrame, weeks: list) -> pd.DataFrame:
    """Remove rows whose target falls in the blind window.

    Belt and braces alongside :func:`assert_blind_allowed`: even a caller that
    built the scored frame without asking could not report a blind number through
    this module's tables.
    """
    if blind_allowed():
        return scored
    start = blind_start_week(weeks)
    if start is None:
        return scored
    kept = scored.loc[pd.to_datetime(scored["target_week"]).dt.date < start]
    return kept.reset_index(drop=True)
