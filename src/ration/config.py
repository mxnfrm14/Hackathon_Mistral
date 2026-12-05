"""Central configuration: every service reads its settings from here, never from os.environ.

Values come from `.env` (gitignored) or the process environment. Missing values only fail
when a service that needs them is first used, with an error that names the variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
    # Prices in USD per million tokens for `mistral_model` (Langfuse shows costs in USD).
    # From docs.mistral.ai/inference/pricing; when unset, no cost is sent to Langfuse.
    mistral_price_input_per_mtok: float | None
    mistral_price_output_per_mtok: float | None

    # Langfuse (the SDK also reads these variables itself)
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str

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
        mistral_price_input_per_mtok=_env_float("MISTRAL_PRICE_INPUT_PER_MTOK"),
        mistral_price_output_per_mtok=_env_float("MISTRAL_PRICE_OUTPUT_PER_MTOK"),
        langfuse_public_key=_env("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=_env("LANGFUSE_SECRET_KEY"),
        langfuse_base_url=_env("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
        clickhouse_host=_env("CLICKHOUSE_HOST"),
        clickhouse_port=int(_env("CLICKHOUSE_PORT", "443")),
        clickhouse_user=_env("CLICKHOUSE_USER", "default"),
        clickhouse_password=_env("CLICKHOUSE_PASSWORD", ""),
        clickhouse_database=_env("CLICKHOUSE_DATABASE", "ration"),
        clickhouse_secure=_env("CLICKHOUSE_SECURE", "true").lower() in ("1", "true", "yes"),
    )
