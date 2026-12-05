"""Health check for every external service. Run with `uv run python -m ration.services`."""

from __future__ import annotations

import sys
from collections.abc import Callable

from ration import db, llm
from ration.forecast import timestral
from ration.observability.tracing import get_langfuse


def _check_clickhouse() -> str:
    version = db.command("SELECT version()")
    return f"ClickHouse {version}, database '{db.get_clickhouse().database}'"


def _check_langfuse() -> str:
    if not get_langfuse().auth_check():
        raise RuntimeError("auth_check returned False")
    return "authenticated"


def _check_mistral() -> str:
    models = llm.get_mistral().models.list()
    return f"{len(models.data or [])} models available"


def _check_timestral() -> str:
    info = timestral.health()
    if info.get("status") != "ok":
        raise RuntimeError(f"unhealthy: {info}")
    result = timestral.forecast_series([1.0, 2.0, 3.0, 4.0], prediction_length=2)
    url = timestral.get_http().base_url
    return f"{info.get('model')} at {url}, test forecast {[round(v, 2) for v in result.median]}"


CHECKS: dict[str, Callable[[], str]] = {
    "clickhouse": _check_clickhouse,
    "langfuse": _check_langfuse,
    "mistral": _check_mistral,
    "timestral": _check_timestral,
}


def check_all() -> dict[str, tuple[bool, str]]:
    """Return {service: (ok, detail)} without raising."""
    results = {}
    for name, check in CHECKS.items():
        try:
            results[name] = (True, check())
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            results[name] = (False, f"{type(exc).__name__}: {exc}")
    return results


def main() -> int:
    results = check_all()
    for name, (ok, detail) in results.items():
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if all(ok for ok, _ in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
