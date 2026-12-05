"""Deterministic weekly market generator.

The engine needs a market to backtest against, and the real data does not exist
yet. This module produces a synthetic one with the properties the brief asks
for: a fixed seed, weekly resolution, per-product seasonality, a volatile price
for fresh produce, shelf lives that make the timing decision matter, and a
promo cycle on flour so that a price forecast has something to predict.

The output is replayable: the same seed and the same parameters always produce
byte-identical CSV files.

Usage::

    from ration.synth.generate_market import GeneratorParams, write_market_csv
    write_market_csv(generate_market(GeneratorParams()), DATA_DIR)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ration.config import DATA_DIR, ISSUED_AT_OFFSET, SEED

# Columns every market frame carries, in order.
MARKET_COLUMNS = ("product", "week_start", "issued_at", "price_eur", "demand_kg")


@dataclass(frozen=True)
class PromoSpec:
    """A recurring promotional cycle: N weeks of discount every few weeks."""

    min_gap_weeks: int = 6
    max_gap_weeks: int = 10
    duration_weeks: int = 2
    min_discount: float = 0.15
    max_discount: float = 0.25


@dataclass(frozen=True)
class ProductSpec:
    """Everything the generator needs to know about one product.

    ``monthly_demand_index`` holds twelve multipliers, January first. A value of
    1.0 means "average month"; 1.6 means "60 % above average".
    """

    name: str
    base_price_eur: float
    base_demand_kg: float
    price_vol: float
    demand_vol: float
    shelf_life_days: int
    capacity_kg: float
    monthly_demand_index: tuple[float, ...] = (1.0,) * 12
    promo: PromoSpec | None = None

    def __post_init__(self) -> None:
        if len(self.monthly_demand_index) != 12:
            raise ValueError(
                f"{self.name}: monthly_demand_index must have 12 entries, "
                f"got {len(self.monthly_demand_index)}"
            )


# Strawberries: spring peak, prices swing hard, and four days of shelf life
# means a purchase is worthless if it lands one week late.
STRAWBERRIES = ProductSpec(
    name="strawberries",
    base_price_eur=6.50,
    base_demand_kg=40.0,
    price_vol=0.12,
    demand_vol=0.18,
    shelf_life_days=4,
    capacity_kg=200.0,
    monthly_demand_index=(
        0.55,
        0.60,
        0.80,
        1.30,
        1.60,
        1.45,
        1.00,
        0.85,
        0.75,
        0.65,
        0.55,
        0.65,
    ),
)

# Leeks: winter peak, ten days of shelf life, so buying two weeks ahead already
# risks throwing stock away.
LEEKS = ProductSpec(
    name="leeks",
    base_price_eur=2.80,
    base_demand_kg=30.0,
    price_vol=0.06,
    demand_vol=0.12,
    shelf_life_days=10,
    capacity_kg=150.0,
    monthly_demand_index=(
        1.50,
        1.45,
        1.25,
        1.00,
        0.80,
        0.70,
        0.65,
        0.70,
        0.85,
        1.10,
        1.35,
        1.50,
    ),
)

# Flour: flat demand, almost flat price except for the promo cycle. A year of
# shelf life makes it the product where buying early is actually safe.
FLOUR = ProductSpec(
    name="flour",
    base_price_eur=0.95,
    base_demand_kg=120.0,
    price_vol=0.02,
    demand_vol=0.05,
    shelf_life_days=365,
    capacity_kg=800.0,
    promo=PromoSpec(),
)

DEFAULT_PRODUCTS: tuple[ProductSpec, ...] = (STRAWBERRIES, LEEKS, FLOUR)


@dataclass(frozen=True)
class GeneratorParams:
    """Knobs for the generator. Defaults match the brief."""

    n_months: int = 36
    products: tuple[ProductSpec, ...] = field(default=DEFAULT_PRODUCTS)
    start_date: date = date(2022, 1, 3)  # a Monday
    seed: int = SEED
    # Correlation between the price noise and the demand noise. The realised
    # price/demand correlation in the CSV is weaker than this, because
    # seasonality and promo cycles add variance that neither series explains:
    # at 0.45 the realised per-product correlation lands around 0.03 to 0.19.
    # Weak, but not zero, and never strong enough to infer one from the other.
    price_demand_correlation: float = 0.45

    @property
    def n_weeks(self) -> int:
        """Number of weekly rows per product (36 months -> 156 weeks)."""
        return round(self.n_months * 52 / 12)

    def product(self, name: str) -> ProductSpec:
        for spec in self.products:
            if spec.name == name:
                return spec
        raise KeyError(f"unknown product: {name}")

    @property
    def product_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.products)


def _weekly_starts(start: date, n_weeks: int) -> list[date]:
    """Monday-aligned week starts, oldest first."""
    return [start + timedelta(weeks=i) for i in range(n_weeks)]


def _issued_at(week_start: date) -> pd.Timestamp:
    """Publication timestamp of a week's row: Monday 06:00 UTC.

    Everything the engine knows about week W becomes readable at this instant
    and not one second earlier.
    """
    naive = datetime.combine(week_start, time(0, 0)) + ISSUED_AT_OFFSET
    return pd.Timestamp(naive.replace(tzinfo=UTC))


def _correlated_noise(
    rng: np.random.Generator, n: int, correlation: float
) -> tuple[np.ndarray, np.ndarray]:
    """Two standard-normal series with the requested sample-free correlation.

    Each draw is ``z_p = rho * z_d + sqrt(1 - rho^2) * z_i``, which gives
    ``corr(z_d, z_p) = rho`` exactly in expectation while keeping both series
    marginally standard normal.
    """
    if not -1.0 <= correlation <= 1.0:
        raise ValueError(f"correlation must be in [-1, 1], got {correlation}")
    z_demand = rng.standard_normal(n)
    z_independent = rng.standard_normal(n)
    z_price = correlation * z_demand + np.sqrt(1.0 - correlation**2) * z_independent
    return z_demand, z_price


def _promo_multipliers(
    rng: np.random.Generator, n_weeks: int, promo: PromoSpec | None
) -> np.ndarray:
    """Multiplicative price factors: 1.0 normally, (1 - discount) during promos.

    Episodes start after a random gap, last ``duration_weeks``, and are
    separated by a fresh random gap drawn in ``[min_gap, max_gap]``.
    """
    multipliers = np.ones(n_weeks, dtype=float)
    if promo is None:
        return multipliers

    week = int(rng.integers(promo.min_gap_weeks, promo.max_gap_weeks + 1))
    while week < n_weeks:
        discount = float(rng.uniform(promo.min_discount, promo.max_discount))
        stop = min(week + promo.duration_weeks, n_weeks)
        multipliers[week:stop] = 1.0 - discount
        gap = int(rng.integers(promo.min_gap_weeks, promo.max_gap_weeks + 1))
        week = stop + gap
    return multipliers


def _generate_product(
    spec: ProductSpec, params: GeneratorParams, product_index: int
) -> pd.DataFrame:
    rng = np.random.default_rng([params.seed, product_index])
    weeks = _weekly_starts(params.start_date, params.n_weeks)
    n = len(weeks)

    z_demand, z_price = _correlated_noise(rng, n, params.price_demand_correlation)
    promo = _promo_multipliers(rng, n, spec.promo)

    months = np.array([w.month - 1 for w in weeks])
    seasonal = np.array(spec.monthly_demand_index, dtype=float)[months]

    demand = spec.base_demand_kg * seasonal * np.exp(spec.demand_vol * z_demand)
    price = spec.base_price_eur * promo * np.exp(spec.price_vol * z_price)

    return pd.DataFrame(
        {
            "product": spec.name,
            "week_start": weeks,
            "issued_at": [_issued_at(w) for w in weeks],
            "price_eur": np.round(price, 4),
            "demand_kg": np.round(demand, 2),
        }
    )


def generate_market(params: GeneratorParams | None = None) -> pd.DataFrame:
    """Build the full synthetic market: one row per product per week."""
    params = params or GeneratorParams()
    frames = [_generate_product(spec, params, index) for index, spec in enumerate(params.products)]
    market = pd.concat(frames, ignore_index=True)
    return market.loc[:, list(MARKET_COLUMNS)]


def _to_csv_ready(market: pd.DataFrame) -> pd.DataFrame:
    out = market.copy()
    out["week_start"] = out["week_start"].map(lambda d: d.isoformat())
    out["issued_at"] = out["issued_at"].map(
        lambda ts: pd.Timestamp(ts).tz_convert("UTC").isoformat()
    )
    return out.loc[:, list(MARKET_COLUMNS)]


def write_market_csv(market: pd.DataFrame, out_dir: Path | str = DATA_DIR) -> list[Path]:
    """Write ``market.csv`` plus one CSV per product. Returns the paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    combined = out_dir / "market.csv"
    _to_csv_ready(market).to_csv(combined, index=False)
    paths.append(combined)

    for product, frame in market.groupby("product", sort=True):
        path = out_dir / f"{product}.csv"
        _to_csv_ready(frame.reset_index(drop=True)).to_csv(path, index=False)
        paths.append(path)
    return paths


def read_market_csv(path: Path | str = DATA_DIR / "market.csv") -> pd.DataFrame:
    """Load a market CSV with explicit dtypes, ready for the engine."""
    frame = pd.read_csv(Path(path))
    missing = [c for c in MARKET_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    frame = frame.loc[:, list(MARKET_COLUMNS)].copy()
    frame["product"] = frame["product"].astype(str)
    frame["week_start"] = pd.to_datetime(frame["week_start"]).dt.date
    frame["issued_at"] = pd.to_datetime(frame["issued_at"], utc=True)
    frame["price_eur"] = frame["price_eur"].astype(float)
    frame["demand_kg"] = frame["demand_kg"].astype(float)
    return frame.sort_values(["product", "week_start"], ignore_index=True)


def main() -> None:
    params = GeneratorParams()
    market = generate_market(params)
    paths = write_market_csv(market)
    print(
        f"{len(market)} rows, {params.n_weeks} weeks x {len(params.products)} products "
        f"-> {len(paths)} files in {DATA_DIR}"
    )


if __name__ == "__main__":
    main()
