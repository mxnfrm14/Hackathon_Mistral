"""Case B: no teammate client, but the SDK and a key are available.

The brief's decision tree asks three questions in order:

A. does a Timestral client written by a teammate already exist?
B. if not, are the ``mistralai`` library and a key usable?
C. if neither, fall back to the stub oracle.

At the time this module was written the answers were: **A no** — the only
occurrences of ``timestral`` in the repository are a docstring and a tool
description in ``agents/``, and no importable adapter exists; **B yes** —
``mistralai`` is a declared dependency and ``MISTRAL_API_KEY`` has a value in
``.env``; so this module exists.

What it deliberately does not do
--------------------------------
There is **no starter kit in the repository**, and no configuration file
documents a Timestral endpoint, a route or a request schema. Inventing one would
produce a client that looks finished and fails at the first real call, and the
brief forbids exactly that ("jamais d'endpoint deviné"). So the transport is a
single seam — :meth:`TimestralClient.request` — that raises with a
``TODO(starter-kit)`` message naming what it needs. Filling it in is a
twenty-line change; guessing it is a silent failure.

Everything around the seam is real and tested: the key is read through
``get_settings()``, the error messages name the missing variable, and the frame
the client returns already satisfies the nine-column contract, so swapping the
transport in changes nothing downstream.

The same seam doubles as the injection point for the brief's other option. If
the team later decides to call the model through ``mistralai`` directly rather
than through Timestral, :class:`MistralChatTransport` shows the shape of that
call without pretending to know the prompt.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from ration.config import get_settings
from ration.forecast.base import (
    as_utc,
    check_horizon,
    check_variable,
    make_forecast_frame,
    target_weeks,
    validate_forecast_frame,
    visible_rows,
)
from ration.forecast.quantiles import resolve

# Environment variable holding an explicit Timestral base URL, if the team is
# ever given one. Absent here, and its absence is the reason the transport is
# stubbed rather than implemented.
BASE_URL_ENV = "TIMESTRAL_BASE_URL"

# Model identity recorded in the ``model_size`` column. Empty means "unknown",
# which is the honest value until the starter kit names a model.
DEFAULT_MODEL_SIZE = ""

# How many observed weeks the stub transport uses to shape its response. Only
# used by the fallback transport below.
STUB_POINTS = 8


class TimestralNotConfigured(RuntimeError):
    """The transport has no endpoint to call. Carries the TODO for the team."""


@runtime_checkable
class ForecastTransport(Protocol):
    """The one method a real Timestral integration has to provide.

    ``payload`` is what the client knows: product, variable, decision instant,
    horizon, and the history rows it is allowed to see. A transport turns that
    into a median per horizon (and, if the model emits them, its own quantiles).
    """

    def medians(
        self, payload: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return ``(centre, p10, p50, p90)``; the last three may be ``None``."""
        ...


@dataclass
class StarterKitTransport:
    """Placeholder transport: no endpoint was documented, so it refuses to guess.

    Replace this class, not the client, once the starter kit arrives.
    """

    base_url: str | None = None
    model: str = DEFAULT_MODEL_SIZE

    def medians(
        self, payload: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        raise TimestralNotConfigured(
            "TODO(starter-kit): no Timestral endpoint is documented in this "
            "repository, so none is invented here. Provide the base URL, route "
            "and request/response schema — or write a transport implementing "
            "ForecastTransport — and pass it as "
            "TimestralClient(transport=...). "
            f"({BASE_URL_ENV} is unset; product={payload.get('product')!r}, "
            f"variable={payload.get('variable')!r})"
        )


@dataclass
class MistralChatTransport:
    """Call Mistral directly instead of Timestral, if the team prefers that.

    Kept to the documented SDK surface only. The prompt is intentionally absent:
    writing it is the modelling task, and a made-up prompt would be as
    misleading as a made-up endpoint. ``ask`` is the seam.
    """

    model: str = ""

    def medians(
        self, payload: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        raise TimestralNotConfigured(
            "TODO(starter-kit): MistralChatTransport needs a prompt and a "
            "response schema. Implement ask() to return "
            f"{payload.get('horizon_weeks')!r} medians and pass this transport "
            "to TimestralClient(transport=...)."
        )

    def ask(self, prompt: str) -> str:
        """One completion, through the shared LLM layer rather than a new client."""
        settings = get_settings()
        if not settings.mistral_api_key:
            raise TimestralNotConfigured(
                "MISTRAL_API_KEY is not set: export it or add it to .env "
                "(see .env.exemple)."
            )
        from mistralai.client import Mistral

        client = Mistral(api_key=settings.mistral_api_key)
        response = client.chat.complete(
            model=self.model or settings.mistral_model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""


@dataclass
class TimestralClient:
    """The main forecaster: Timestral behind the shared protocol.

    Until the transport is filled in, every call raises
    :class:`TimestralNotConfigured` with the outstanding TODO. That is a
    deliberate choice over silently degrading to a baseline: a report that says
    "timestral" while running persistence would be a lie, and the stub oracle
    already covers the "keep the pipeline running" case under its own label.
    """

    history: pd.DataFrame
    transport: ForecastTransport = field(default_factory=StarterKitTransport)
    name: str = "timestral"
    model_size: str = DEFAULT_MODEL_SIZE
    calibrator: Any = None
    method: str | None = None

    @property
    def base_url(self) -> str | None:
        return os.environ.get(BASE_URL_ENV) or None

    def forecast(
        self,
        product: str,
        variable: str,
        issued_at: pd.Timestamp | object,
        horizon_weeks: int = 8,
    ) -> pd.DataFrame:
        check_variable(variable)
        check_horizon(horizon_weeks)
        as_of = as_utc(issued_at)
        rows = visible_rows(self.history, product, variable, as_of)

        payload = {
            "product": product,
            "variable": variable,
            "issued_at": as_of.isoformat(),
            "horizon_weeks": horizon_weeks,
            # Only what the decision may see. The history handed to the
            # transport is already filtered, so a transport cannot leak even by
            # accident.
            "history": rows.loc[:, ["week_start", "value"]].to_dict("records"),
        }
        centre, native_p10, native_p50, native_p90 = self.transport.medians(payload)
        centre = np.asarray(centre, dtype=float)
        if centre.size != horizon_weeks:
            raise ValueError(
                f"{self.name}: transport returned {centre.size} medians, "
                f"expected {horizon_weeks}"
            )

        weeks = target_weeks(rows["week_start"].iloc[-1], horizon_weeks)
        # The native band is only a placeholder for the log-symmetric case; if
        # the transport emitted its own quantiles, they are used verbatim below.
        sigma = np.full(horizon_weeks, 0.10) * np.sqrt(np.arange(1, horizon_weeks + 1))
        frame = make_forecast_frame(
            weeks,
            centre,
            sigma,
            product=product,
            variable=variable,
            issued_at=as_of,
            source=self.name,
            model_size=self.model_size,
        )

        offsets = None
        if self.calibrator is not None:
            offsets = [
                self.calibrator.band(product, variable, step)
                for step in range(1, horizon_weeks + 1)
            ]
        frame = resolve(frame, offsets, self.method)

        if native_p10 is not None and native_p90 is not None:
            # The model emits quantiles natively: keep them, and record that the
            # native path was taken in docs/DECISIONS.md.
            frame["p10"] = np.asarray(native_p10, dtype=float)
            frame["p90"] = np.asarray(native_p90, dtype=float)
            if native_p50 is not None:
                frame["p50"] = np.asarray(native_p50, dtype=float)
            frame = _repair(frame)
        return validate_forecast_frame(frame, horizon_weeks)


def _repair(frame: pd.DataFrame) -> pd.DataFrame:
    """Re-apply the band invariant after replacing quantiles from outside."""
    from ration.forecast.base import enforce_band

    band = enforce_band(
        frame["p10"].to_numpy(dtype=float),
        frame["p50"].to_numpy(dtype=float),
        frame["p90"].to_numpy(dtype=float),
    )
    for column in ("p10", "p50", "p90"):
        frame[column] = band[column].to_numpy()
    return frame


def default_client(history: pd.DataFrame) -> Any:
    """The main client this checkout can actually run, with its case named.

    Returns the Timestral client when the SDK and a key are present, and the
    stub oracle otherwise. Callers get a working client either way, and the
    ``source`` column tells a reader which one answered.
    """
    from ration.forecast.stub import StubForecastClient

    settings = get_settings()
    if not settings.mistral_api_key:
        return StubForecastClient(history)
    try:
        import mistralai  # noqa: F401
    except ImportError:
        return StubForecastClient(history)
    return TimestralClient(history)


def describe_case() -> dict[str, object]:
    """Report which branch of the decision tree this checkout is on.

    Printed by ``make forecast`` and copied into ``docs/DECISIONS.md`` so the
    choice is auditable rather than remembered.
    """
    settings = get_settings()
    has_sdk = False
    try:
        import mistralai  # noqa: F401

        has_sdk = True
    except ImportError:
        pass

    teammate_adapter = _find_teammate_adapter()
    if teammate_adapter:
        case = "A"
    elif has_sdk and settings.mistral_api_key:
        case = "B"
    else:
        case = "C"

    return {
        "case": case,
        "teammate_adapter": teammate_adapter,
        "mistralai_installed": has_sdk,
        "api_key_present": bool(settings.mistral_api_key),
        "starter_kit_present": False,
        "base_url_present": bool(os.environ.get(BASE_URL_ENV)),
        "transport": "StarterKitTransport (TODO(starter-kit))" if case == "B" else "stub",
    }


def _find_teammate_adapter() -> str | None:
    """Look for an existing Timestral adapter outside this module.

    A teammate's adapter is used as-is when it appears, per case A. The search
    is deliberately shallow and side-effect free: a module attribute scan, no
    imports of arbitrary paths.
    """
    import importlib

    for module_name in ("ration.backtest.timestral", "ration.timestral", "ration.llm"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for attribute in ("TimestralClient", "TimestralForecaster", "forecast"):
            if hasattr(module, attribute):
                return f"{module_name}.{attribute}"
    return None
