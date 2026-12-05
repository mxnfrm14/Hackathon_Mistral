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

Service settings (Mistral, Langfuse, ClickHouse) live in ``Settings``, loaded from
``.env`` by ``get_settings()``. Missing values only fail when a service that needs
them is first used, with an error that names the variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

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
        raise ValueError(f"unknown variable {variable!r}, expected one of {VARIABLES}") from None


# ---------------------------------------------------------------------------
# Service settings (read from .env)
# ---------------------------------------------------------------------------

PROJECT_ROOT = REPO_ROOT


class MissingSettingError(RuntimeError):
    """A required environment variable is not set."""


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, default)
    if value is not None and value.strip() == "":
        return default
    return value


def _env_float(name: str) -> float | None:
    value = _env(name)
    return float(value) if value is not None else None


@dataclass(frozen=True)
class Settings:
    # Mistral
    mistral_api_key: str | None
    mistral_model: str
    mistral_timeout_ms: int  # per-request timeout of the chat calls (reasoning models are slow)
    # Prices in USD per million tokens for `mistral_model` (Langfuse shows costs in USD).
    # From docs.mistral.ai/inference/pricing; when unset, no cost is sent to Langfuse.
    mistral_price_input_per_mtok: float | None
    mistral_price_output_per_mtok: float | None

    # Langfuse (the SDK also reads these variables itself)
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str

    # Timestral forecast API (team-hosted, no auth). Comma-separated candidate URLs,
    # tried in order: the first whose /health answers is used.
    timestral_base_urls: tuple[str, ...]
    timestral_timeout_s: float

    # ClickHouse
    clickhouse_host: str | None
    clickhouse_port: int
    clickhouse_user: str
    clickhouse_password: str
    clickhouse_database: str
    clickhouse_secure: bool

    def require(self, *names: str) -> None:
        """Raise MissingSettingError if any of the given fields is empty."""
        missing = [n.upper() for n in names if not getattr(self, n)]
        if missing:
            raise MissingSettingError(
                f"Missing environment variable(s): {', '.join(missing)}. "
                "Set them in .env (see .env.exemple)."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process (call get_settings.cache_clear() in tests)."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        mistral_api_key=_env("MISTRAL_API_KEY"),
        mistral_model=_env("MISTRAL_MODEL", "mistral-large-latest"),
        mistral_timeout_ms=int(_env("MISTRAL_TIMEOUT_MS", "180000")),
        mistral_price_input_per_mtok=_env_float("MISTRAL_PRICE_INPUT_PER_MTOK"),
        mistral_price_output_per_mtok=_env_float("MISTRAL_PRICE_OUTPUT_PER_MTOK"),
        langfuse_public_key=_env("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=_env("LANGFUSE_SECRET_KEY"),
        langfuse_base_url=_env("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
        timestral_base_urls=tuple(
            u.strip()
            for u in _env(
                "TIMESTRAL_BASE_URL", "http://localhost:8000,https://timestral.soqabee.fr"
            ).split(",")
            if u.strip()
        ),
        timestral_timeout_s=float(_env("TIMESTRAL_TIMEOUT_S", "60")),
        clickhouse_host=_env("CLICKHOUSE_HOST"),
        clickhouse_port=int(_env("CLICKHOUSE_PORT", "443")),
        clickhouse_user=_env("CLICKHOUSE_USER", "default"),
        clickhouse_password=_env("CLICKHOUSE_PASSWORD", ""),
        clickhouse_database=_env("CLICKHOUSE_DATABASE", "ration"),
        clickhouse_secure=_env("CLICKHOUSE_SECURE", "true").lower() in ("1", "true", "yes"),
    )
