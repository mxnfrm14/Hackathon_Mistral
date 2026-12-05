"""Shared constants and paths for the backtest engine.

Two conventions are defined here because they are used everywhere and must
never be redefined locally:

``CONSUMPTION_LAG_WEEKS``
    A purchase decided in week ``W`` arrives in stock at week ``W + LAG`` and
    therefore covers the demand of week ``W + LAG``. With the default of 1,
    buying in week W covers week W+1.

``ISSUED_AT_OFFSET``
    A weekly row for week ``W`` is published on Monday of that week at 06:00
    UTC. A decision taken at that instant may use that row, and nothing
    published later.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

# Fixed seed for every stochastic step in the project. Reproducibility is a
# hard requirement: the same seed must give byte-identical synthetic data.
SEED = 42

# A purchase decided in week W covers the demand of week W + LAG.
CONSUMPTION_LAG_WEEKS = 1

# Weekly rows are published at Monday 06:00 UTC of their own week.
ISSUED_AT_OFFSET = timedelta(hours=6)

# Repository layout. ``config.py`` lives at ``<repo>/src/ration/config.py``.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "synth"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Variables the engine forecasts. Used as dictionary keys in ``WeekContext``.
VARIABLES = ("demand_kg", "purchase_price_eur")

# Where each forecast variable lives in the market frame. The market CSV uses
# the short column names; the engine uses the explicit ones. Keeping the mapping
# in one place means a real data source only has to match the right-hand side.
TRUTH_COLUMNS = {
    "demand_kg": "demand_kg",
    "purchase_price_eur": "price_eur",
}

# A price episode is a week whose realised price sits more than this fraction
# above its trailing 4-week mean. Pre-registered before any result was seen.
EPISODE_THRESHOLD = 0.08
EPISODE_TRAILING_WEEKS = 4

# Bootstrap and placebo settings.
BOOTSTRAP_RESAMPLES = 1000
PLACEBO_DRAWS = 1000


def truth_column(variable: str) -> str:
    """Market-frame column holding ``variable``."""
    try:
        return TRUTH_COLUMNS[variable]
    except KeyError:
        raise ValueError(
            f"unknown variable {variable!r}, expected one of {VARIABLES}"
        ) from None
