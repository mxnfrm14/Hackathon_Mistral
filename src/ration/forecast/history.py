"""Where the forecast module gets its history.

The forecast module must stand on its own: teammates are building the backtest
engine and the data layer in parallel, and at any given moment one of them may
not exist yet. So the lookup is a ladder, tried in order, and every rung is
announced in :attr:`HistorySource` rather than guessed at:

1. a loader exported by the backtest module, if the engine provides one. Their
   loader is authoritative — it knows about the merchant export, the database
   dump, whatever exists by then. We ask for it by name and use it untouched.
2. ``data/synth/market.csv``, the generator's output, if it has been written.
3. the generator itself, in memory, at the same fixed seed. This is what keeps
   a fresh clone working: ``make forecast`` on a checkout that never ran
   ``make synth`` still produces a report, and nothing is written to disk that
   the user did not ask for.

The frame returned is always the market frame: one row per product per week,
with ``product, week_start, issued_at, price_eur, demand_kg``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ration.config import DATA_DIR

# Loader names we accept from the backtest module, most specific first. A
# teammate implementing one of these is picked up without touching this module.
BACKTEST_LOADERS: tuple[str, ...] = ("load_history", "load_market", "read_market")


@dataclass(frozen=True)
class HistorySource:
    """Where the history came from, and how to say it in a report."""

    kind: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind} ({self.detail})"


def _from_backtest_module() -> tuple[pd.DataFrame, HistorySource] | None:
    """Call the engine's own loader, if it exposes one."""
    try:
        import ration.backtest as backtest
    except ImportError:
        return None

    for name in BACKTEST_LOADERS:
        loader = getattr(backtest, name, None)
        if callable(loader):
            frame = loader()
            return frame, HistorySource("backtest", f"ration.backtest.{name}()")
    return None


def _from_csv(path: Path) -> tuple[pd.DataFrame, HistorySource] | None:
    if not path.exists():
        return None
    from ration.synth.generate_market import read_market_csv

    return read_market_csv(path), HistorySource("csv", str(path))


def _from_generator() -> tuple[pd.DataFrame, HistorySource]:
    from ration.synth.generate_market import GeneratorParams, generate_market

    params = GeneratorParams()
    return generate_market(params), HistorySource(
        "generator", f"in-memory, seed {params.seed}, {params.n_weeks} weeks"
    )


def load_history(
    path: Path | str | None = None,
    *,
    prefer: str | None = None,
) -> pd.DataFrame:
    """The realised weekly market, however this checkout happens to have it.

    Parameters
    ----------
    path:
        An explicit CSV to read. Skips the ladder.
    prefer:
        ``"backtest"``, ``"csv"`` or ``"generator"`` to jump straight to one
        rung. Used by tests; the default walks the ladder.

    Raises
    ------
    ValueError
        If ``prefer`` names a rung that is not available and cannot be reached.
    """
    if path is not None:
        resolved = _from_csv(Path(path))
        if resolved is None:
            raise ValueError(f"no market CSV at {path}")
        return resolved[0]

    if prefer is not None:
        rung = _load_rung(prefer)
        if rung is None:
            raise ValueError(f"history source {prefer!r} is not available")
        return rung[0]

    for rung in (_from_backtest_module, lambda: _from_csv(DATA_DIR / "market.csv")):
        resolved = rung()
        if resolved is not None:
            return resolved[0]
    return _from_generator()[0]


def load_history_with_source(
    path: Path | str | None = None, *, prefer: str | None = None
) -> tuple[pd.DataFrame, HistorySource]:
    """Same ladder as :func:`load_history`, but also report which rung answered.

    The report prints this: a reader of ``reports/forecast_quality.md`` is
    entitled to know whether the numbers came from a database or from the
    generator.
    """
    if path is not None:
        resolved = _from_csv(Path(path))
        if resolved is None:
            raise ValueError(f"no market CSV at {path}")
        return resolved

    if prefer is not None:
        rung = _load_rung(prefer)
        if rung is None:
            raise ValueError(f"history source {prefer!r} is not available")
        return rung

    for rung in (_from_backtest_module, lambda: _from_csv(DATA_DIR / "market.csv")):
        resolved = rung()
        if resolved is not None:
            return resolved
    return _from_generator()


def _load_rung(name: str) -> tuple[pd.DataFrame, HistorySource] | None:
    if name == "backtest":
        return _from_backtest_module()
    if name == "csv":
        return _from_csv(DATA_DIR / "market.csv")
    if name == "generator":
        return _from_generator()
    raise ValueError(
        f"unknown history source {name!r}, expected 'backtest', 'csv' or 'generator'"
    )


def week_grid(history: pd.DataFrame, product: str) -> list:
    """The weeks one product is observed on, oldest first."""
    rows = history.loc[history["product"] == product]
    if rows.empty:
        raise ValueError(f"no history for product {product!r}")
    return list(rows.sort_values("week_start")["week_start"])
