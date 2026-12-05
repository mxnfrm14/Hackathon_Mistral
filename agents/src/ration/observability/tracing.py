"""Langfuse tracing, disabled gracefully when no keys are configured."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class _NoopObservation:
    def update(self, **_: Any) -> None:
        pass


def enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def _client():
    from langfuse import get_client

    return get_client()


@contextmanager
def observe(name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    """One Langfuse observation (span, agent, tool, generation...)."""
    if not enabled():
        yield _NoopObservation()
        return
    with _client().start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
        yield obs


def current_trace_id() -> str:
    if not enabled():
        return ""
    return _client().get_current_trace_id() or ""


def score(name: str, value: float | str, comment: str | None = None) -> None:
    if enabled():
        _client().score_current_trace(name=name, value=value, comment=comment)


def flush() -> None:
    if enabled():
        _client().flush()
