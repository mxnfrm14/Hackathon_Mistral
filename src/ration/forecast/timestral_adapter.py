"""Case A: the team's Timestral client exists, so this module only adapts it.

The brief's decision tree asks, in order, whether a teammate's Timestral client
already exists. It does now: :class:`ration.forecast.timestral.TimestralForecastClient`
talks to the team-hosted API over httpx, with a contract read from the server's
own ``/openapi.json``. When that is the situation, the brief is explicit — plug
into it and write *only* the adapter that turns its output into the shared
record. Nothing in their client is reimplemented or second-guessed here.

Two shapes meet in this file
----------------------------
Their client returns ``target_week, p10, p50, p90``, which is what the backtest
engine consumes. This module's contract adds five metadata columns so a scored
row can name the model that produced it. :class:`TimestralAdapter` is the single
place where the first becomes the second, through
:func:`ration.forecast.base.enrich_frame`. The numbers are copied, never
recomputed: Timestral stays accountable for them.

Native quantiles are kept
-------------------------
Their API serves 21 quantile levels and the client reads P10, P50 and P90 off
them, so
the model emits quantiles natively. Per the pre-registered rule that is the
``native`` method: the band is used as the model produced it, and residual
calibration is **not** layered on top. The adapter therefore accepts a
``calibrator`` only so the report can treat every client uniformly, and
deliberately does not apply it. Calibrating a band that was already emitted with
its own uncertainty would double-count it.

What this module will not do
----------------------------
It does not probe the network. ``describe_case`` reports what is *installed and
configured*, not what is *reachable*: a health check at import time would make
``make test`` depend on a server being up. Whether the API answers is discovered
at the first real call, and the report catches that and says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ration.config import get_settings
from ration.forecast.base import CORE_COLUMNS, enrich_frame, validate_forecast_frame

# Where the team's client lives. Named once, so a rename is a one-line change.
TEAM_CLIENT_MODULE = "ration.forecast.timestral"
TEAM_CLIENT_ATTRIBUTE = "TimestralForecastClient"

# The `source` tag the adapter emits when the team's client names itself
# something this module's closed set does not know.
DEFAULT_SOURCE = "timestral"


def team_client_class() -> type | None:
    """The team's client class, or ``None`` if this checkout does not have it.

    The import is attempted lazily and its failure is caught, including an
    ``ImportError`` raised by one of *its* dependencies: a checkout that has the
    forecast module but not the optional LLM/observability stack must still be
    able to import ``ration.forecast`` and run the baselines.
    """
    import importlib

    try:
        module = importlib.import_module(TEAM_CLIENT_MODULE)
    except ImportError:
        return None
    client = getattr(module, TEAM_CLIENT_ATTRIBUTE, None)
    return client if isinstance(client, type) else None


@dataclass
class TimestralAdapter:
    """The team's Timestral client, wearing this module's nine-column contract.

    ``client`` is an already-built instance, which is what makes this testable
    offline: a test passes the team's own client wired to an httpx mock, and the
    adapter is exercised on real responses without a network.
    """

    history: pd.DataFrame
    client: Any = None
    name: str = DEFAULT_SOURCE
    model_size: str = ""
    calibrator: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.client is None:
            cls = team_client_class()
            if cls is None:
                raise ImportError(
                    f"no {TEAM_CLIENT_ATTRIBUTE} in {TEAM_CLIENT_MODULE}; this "
                    "checkout is not on case A, so use default_client() instead"
                )
            self.client = cls(self.history)
        # Trust the client's own labels over the defaults above: it knows which
        # variant it is (with or without the event calendar) and how big it is.
        self.name = str(getattr(self.client, "name", "") or self.name)
        self.model_size = str(getattr(self.client, "model_size", "") or self.model_size)

    def forecast(
        self,
        product: str,
        variable: str,
        issued_at: pd.Timestamp | object,
        horizon_weeks: int = 8,
    ) -> pd.DataFrame:
        """Forecast, then attach the metadata the contract requires.

        The client's own answer is validated first, so a malformed response is
        reported against the client that produced it rather than against the
        adapter that wrapped it.
        """
        core = self.client.forecast(product, variable, issued_at, horizon_weeks)
        core = validate_forecast_frame(core, horizon_weeks)
        enriched = enrich_frame(
            core,
            product=product,
            variable=variable,
            issued_at=issued_at,
            source=self.name,
            model_size=self.model_size,
        )
        return validate_forecast_frame(enriched, horizon_weeks)


def describe_case() -> dict[str, object]:
    """Which branch of the decision tree this checkout is on, and why.

    Printed by ``make forecast`` and copied into ``docs/DECISIONS.md`` so the
    choice is auditable rather than remembered. No network is touched: a
    configured-but-unreachable API reports as reachable-unknown, and the report
    says so if the call then fails.
    """
    settings = get_settings()
    cls = team_client_class()
    return {
        "case": "A" if cls is not None else "C",
        "teammate_adapter": (
            f"{TEAM_CLIENT_MODULE}.{TEAM_CLIENT_ATTRIBUTE}" if cls is not None else None
        ),
        "starter_kit_present": True,
        "base_urls": list(settings.timestral_base_urls),
        "timeout_s": settings.timestral_timeout_s,
        "reachability": "not probed",
        "transport": "httpx against the team-hosted API" if cls is not None else "stub",
    }


def default_client(history: pd.DataFrame) -> Any:
    """The main client this checkout can actually run, with its case named.

    The team's client when it exists, the stub oracle otherwise. Callers get a
    working client either way, and the ``source`` column tells a reader which one
    answered. Reachability is not checked here: building the client is free, and
    the failure belongs to the call, where the report can describe it.
    """
    from ration.forecast.stub import StubForecastClient

    if team_client_class() is None:
        return StubForecastClient(history)
    return TimestralAdapter(history)


__all__ = [
    "CORE_COLUMNS",
    "DEFAULT_SOURCE",
    "TEAM_CLIENT_ATTRIBUTE",
    "TEAM_CLIENT_MODULE",
    "TimestralAdapter",
    "default_client",
    "describe_case",
    "team_client_class",
]
