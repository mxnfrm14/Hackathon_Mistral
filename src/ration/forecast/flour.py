"""Flour, version 2: a base price times a promotion regime.

Flour is the one product where a direct price forecast is the wrong shape. Its
price is not a random walk that drifts; it is a base index that barely moves,
punctuated by short, deep promotions::

    p_t = p_base * (1 - d_t)

with ``d_t = 0`` outside a promotion and roughly ``0.15`` to ``0.25`` inside one.
Fitting that directly wastes the model's capacity re-learning the base every
week, and it hides the thing the buyer cares about — whether a promo is coming.

So the model is split in two, and only for flour:

``p_base``
    forecast by the main client, but on a **deflated** history: promotion weeks
    have their price replaced by the trailing median, so what the main client
    sees is the base index alone.
``d_t``
    forecast by a calendar model: for each ISO week, the share of training weeks
    in that calendar week that were promoted, and the mean depth when they were.
    Flour promotions recur on a cycle, so the calendar week carries real signal.

Fruits and vegetables stay on the direct path (V1): their price *is* the signal,
and a two-regime split would invent a base index that does not exist.

When a real promotion log is available — ``data/metro_promos.*``, supplied by
the team — it overrides the predicted depth for the weeks it covers. A promotion
that is *known* is not forecast, it is read, and pretending otherwise would
throw away the best information in the building.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ration.config import REPO_ROOT
from ration.forecast.base import (
    ForecastClient,
    as_utc,
    check_horizon,
    check_variable,
    enforce_band,
    validate_forecast_frame,
    visible_rows,
)

FLOUR = "flour"
PRICE = "purchase_price_eur"

# A week counts as promoted when its price sits at least this far below the
# trailing median. The generator draws depths in 0.15–0.25, so 0.10 catches
# every promotion and no noise: flour's non-promo weekly volatility is 0.02.
PROMO_THRESHOLD = 0.10
TRAILING_WEEKS = 8

# Rows of history needed before a trailing median means anything.
MIN_TRAILING = 3

# Where a teammate's promotion log is looked for, in preference order. CSV and
# Parquet are read without extra dependencies; anything else is skipped with a
# note rather than raising, because a missing optional file must not block a run.
PROMO_GLOBS: tuple[str, ...] = ("metro_promos.csv", "metro_promos.parquet")

# Columns a promotion log is expected to provide. Either a depth or a discount.
PROMO_WEEK_COLUMN = "week_start"
PROMO_DEPTH_COLUMNS: tuple[str, ...] = ("discount", "depth", "discount_pct")


@dataclass(frozen=True)
class PromoCalendar:
    """Promotion probability and depth by ISO calendar week.

    Learned on the training window only. A calendar week that was never promoted
    in training gets probability zero, which is the honest answer: we have no
    evidence a promotion happens there.
    """

    probability: dict[int, float]
    depth: dict[int, float]
    default_depth: float
    n_weeks_observed: int = 0

    @classmethod
    def learn(
        cls,
        flagged: pd.DataFrame,
        *,
        train_end: object | None = None,
        fallback_depth: float = 0.20,
    ) -> PromoCalendar:
        """Build the calendar from a frame carrying ``week_start`` and ``is_promo``.

        ``train_end`` restricts learning to the training window, so the calendar
        is never shaped by validation or test weeks.
        """
        required = ("week_start", "is_promo", "depth")
        missing = [c for c in required if c not in flagged.columns]
        if missing:
            raise ValueError(f"promo frame missing columns {missing}")
        if flagged.empty:
            raise ValueError("cannot learn a promotion calendar from no weeks")

        window = flagged
        if train_end is not None:
            cutoff = train_end.date() if hasattr(train_end, "date") else train_end
            window = window.loc[window["week_start"] <= cutoff]
        if window.empty:
            window = flagged

        iso = pd.to_datetime(window["week_start"]).dt.isocalendar().week
        frame = window.assign(iso_week=iso.to_numpy())
        grouped = frame.groupby("iso_week", sort=True)

        probability = {
            int(week): float(group["is_promo"].mean())
            for week, group in grouped
        }
        depth = {}
        for week, group in grouped:
            promoted = group.loc[group["is_promo"], "depth"]
            depth[int(week)] = (
                float(promoted.mean()) if not promoted.empty else fallback_depth
            )

        promoted_all = window.loc[window["is_promo"], "depth"]
        default = (
            float(promoted_all.mean()) if not promoted_all.empty else fallback_depth
        )
        return cls(
            probability=probability,
            depth=depth,
            default_depth=default,
            n_weeks_observed=len(window),
        )

    def expected_depth(self, week: object) -> float:
        """Expected promotional depth for a target week, in ``[0, 1)``.

        A probability times a depth: 0.3 chance of a 0.2 cut is an expected 0.06
        off the base price. Multiplying the two rather than thresholding the
        probability keeps the forecast smooth, which is what a cost model wants.
        """
        iso = int(pd.Timestamp(week).isocalendar().week)
        probability = self.probability.get(iso, 0.0)
        if probability <= 0.0:
            return 0.0
        depth = self.depth.get(iso, self.default_depth)
        return float(np.clip(probability * depth, 0.0, 0.95))


def detect_promos(
    history: pd.DataFrame,
    product: str = FLOUR,
    *,
    threshold: float = PROMO_THRESHOLD,
    trailing_weeks: int = TRAILING_WEEKS,
) -> pd.DataFrame:
    """Flag the weeks whose price is a promotion, with its depth.

    A week is promoted when its price is at least ``threshold`` below the median
    of the ``trailing_weeks`` weeks *before* it. The baseline is strictly
    trailing, so week ``t``'s flag never depends on week ``t`` or later — the
    detection is safe to store for the whole history and filter by decision
    instant afterwards.

    Returns one row per week with ``week_start, price_eur, baseline, depth,
    is_promo``.
    """
    rows = history.loc[history["product"] == product]
    rows = rows.sort_values("week_start", ignore_index=True)
    if rows.empty:
        raise ValueError(f"no history for product {product!r}")

    prices = rows["price_eur"].to_numpy(dtype=float)
    weeks = list(rows["week_start"])

    baseline = np.full(prices.size, np.nan)
    for index in range(prices.size):
        prior = prices[max(0, index - trailing_weeks) : index]
        if prior.size >= MIN_TRAILING:
            baseline[index] = float(np.median(prior))

    depth = np.zeros(prices.size)
    is_promo = np.zeros(prices.size, dtype=bool)
    for index in range(prices.size):
        level = baseline[index]
        if not np.isfinite(level) or level <= 0.0:
            continue
        gap = 1.0 - prices[index] / level
        if gap >= threshold:
            is_promo[index] = True
            depth[index] = float(np.clip(gap, 0.0, 0.95))

    return pd.DataFrame(
        {
            "week_start": weeks,
            "price_eur": prices,
            "baseline": baseline,
            "depth": depth,
            "is_promo": is_promo,
        }
    )


def read_promo_log(path: Path | str) -> pd.DataFrame:
    """Read a teammate's promotion log into ``week_start, discount``.

    The file's exact schema is theirs to choose, so the reader is tolerant about
    the depth column name and strict about the week column: without a week there
    is nothing to join on. An unsupported extension raises, because silently
    ignoring a file the team deliberately placed would be worse than a clear
    error.
    """
    path = Path(path)
    if not path.exists():
        raise ValueError(f"no promotion log at {path}")
    if path.suffix == ".csv":
        raw = pd.read_csv(path)
    elif path.suffix in (".parquet", ".pq"):
        raw = pd.read_parquet(path)
    else:
        raise ValueError(
            f"unsupported promotion log format {path.suffix!r}; "
            "export it as .csv or .parquet"
        )

    if PROMO_WEEK_COLUMN not in raw.columns:
        raise ValueError(
            f"{path.name}: missing {PROMO_WEEK_COLUMN!r}; "
            f"found {list(raw.columns)}"
        )
    depth_column = next(
        (column for column in PROMO_DEPTH_COLUMNS if column in raw.columns), None
    )
    if depth_column is None:
        raise ValueError(
            f"{path.name}: needs one of {PROMO_DEPTH_COLUMNS}; found {list(raw.columns)}"
        )

    out = pd.DataFrame(
        {
            "week_start": pd.to_datetime(raw[PROMO_WEEK_COLUMN]).dt.date,
            "discount": raw[depth_column].astype(float),
        }
    )
    # A percentage column is common in exports; normalise it to a fraction.
    if out["discount"].max() > 1.0:
        out["discount"] = out["discount"] / 100.0
    return out.loc[out["discount"] > 0.0].reset_index(drop=True)


def find_promo_log(data_dir: Path | None = None) -> Path | None:
    """The first promotion log that exists, or None."""
    root = Path(data_dir) if data_dir is not None else REPO_ROOT / "data"
    for name in PROMO_GLOBS:
        candidate = root / name
        if candidate.exists():
            return candidate
    return None


def base_price_history(
    history: pd.DataFrame,
    product: str = FLOUR,
    *,
    threshold: float = PROMO_THRESHOLD,
    trailing_weeks: int = TRAILING_WEEKS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(deflated_history, promo_flags)`` for the flour base index.

    Promotion weeks have their price replaced by the trailing baseline, so a
    client fitting on this frame sees ``p_base`` and not the dips. Every other
    column, and every other product, is passed through untouched.
    """
    flags = detect_promos(
        history, product, threshold=threshold, trailing_weeks=trailing_weeks
    )

    out = history.copy()
    mask = (out["product"] == product) & out["week_start"].isin(
        set(flags.loc[flags["is_promo"], "week_start"])
    )
    if mask.any():
        baseline = dict(zip(flags["week_start"], flags["baseline"], strict=True))
        replacement = out.loc[mask, "week_start"].map(baseline)
        # Only replace where a trailing baseline exists; early weeks have none.
        usable = replacement.notna()
        target = out.loc[mask].index[usable]
        out.loc[target, "price_eur"] = replacement[usable].to_numpy(dtype=float)
    return out, flags


@dataclass
class FlourRegimeClient:
    """Flour's two-regime price model, wrapped around the main client.

    Delegates everything that is not flour's purchase price straight to the main
    client, so it is drop-in wherever a ``ForecastClient`` is expected and only
    flour's price changes behaviour.
    """

    base_client: ForecastClient
    history: pd.DataFrame
    name: str = "timestral"
    product: str = FLOUR
    train_end: object | None = None
    promo_path: Path | str | None = None
    calendar: PromoCalendar | None = None
    known_promos: pd.DataFrame | None = None
    _flags: pd.DataFrame | None = field(init=False, repr=False, default=None)
    _calendar_key: object | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        if self.promo_path is None:
            self.promo_path = find_promo_log()

    def promo_flags(self) -> pd.DataFrame:
        """Detected promotions, computed once and cached."""
        if self._flags is None:
            _, self._flags = base_price_history(self.history, self.product)
        return self._flags

    def promotion_calendar(self, as_of: object | None = None) -> PromoCalendar:
        """The calendar of promotion likelihood, learned from weeks already known.

        ``as_of`` is the decision instant's week. Passing it is not optional in
        spirit: the calendar describes what fraction of past weeks in a calendar
        week were promoted, and a "past" that includes the weeks being forecast
        would leak the answer straight into the prediction. When a caller omits
        it the configured ``train_end`` is used, and if neither is set the
        calendar is learned from everything — which is only correct when the
        whole frame is already historical, as in a standalone evaluation.

        The learned calendar is cached per cutoff so a loop over weeks does not
        refit it, and so two different decisions cannot silently share one.
        """
        cutoff = as_of if as_of is not None else self.train_end
        key = None if cutoff is None else cutoff
        if self.calendar is not None and self._calendar_key == key:
            return self.calendar
        self.calendar = PromoCalendar.learn(self.promo_flags(), train_end=cutoff)
        self._calendar_key = key
        return self.calendar

    def promotions(self) -> pd.DataFrame:
        """The known promotion log, read once and cached; empty when absent."""
        if self.known_promos is None:
            if self.promo_path is not None and Path(self.promo_path).exists():
                self.known_promos = read_promo_log(self.promo_path)
            else:
                self.known_promos = pd.DataFrame(
                    {"week_start": [], "discount": []}
                )
        return self.known_promos

    def expected_depth(self, week: object, as_of: object | None = None) -> float:
        """Depth for one target week: read when known, forecast otherwise."""
        known = self.promotions()
        if not known.empty:
            match = known.loc[known["week_start"] == week, "discount"]
            if not match.empty:
                return float(np.clip(match.iloc[0], 0.0, 0.95))
        return self.promotion_calendar(as_of).expected_depth(week)

    def forecast(
        self,
        product: str,
        variable: str,
        issued_at: pd.Timestamp | object,
        horizon_weeks: int = 8,
    ) -> pd.DataFrame:
        check_variable(variable)
        check_horizon(horizon_weeks)
        if product != self.product or variable != PRICE:
            # Fruit, vegetables, and flour's demand stay on the direct path.
            return self.base_client.forecast(
                product, variable, issued_at, horizon_weeks
            )

        as_of = as_utc(issued_at)
        frame = self.base_client.forecast(product, variable, as_of, horizon_weeks)
        frame = validate_forecast_frame(frame, horizon_weeks)

        # Learn the promo calendar only from weeks this decision may see.
        visible_last = self._last_visible_week(as_of)
        depths = np.array(
            [self.expected_depth(week, visible_last) for week in frame["target_week"]],
            dtype=float,
        )
        if not np.any(depths):
            return frame

        # Scaling all three quantiles by the same factor preserves their order,
        # so the band stays valid without a repair pass.
        scaled = frame.copy()
        for column in ("p10", "p50", "p90"):
            scaled[column] = scaled[column].to_numpy(dtype=float) * (1.0 - depths)
        band = enforce_band(
            scaled["p10"].to_numpy(dtype=float),
            scaled["p50"].to_numpy(dtype=float),
            scaled["p90"].to_numpy(dtype=float),
        )
        for column in ("p10", "p50", "p90"):
            scaled[column] = band[column].to_numpy()
        return validate_forecast_frame(scaled, horizon_weeks)

    def visible_weeks(self, issued_at: pd.Timestamp | object) -> list:
        """Weeks the decision may see; exposed so a test can assert the filter."""
        return list(visible_rows(self.history, self.product, PRICE, issued_at)["week_start"])

    def _last_visible_week(self, as_of: pd.Timestamp) -> object | None:
        weeks = self.visible_weeks(as_of)
        return weeks[-1] if weeks else None
