"""Langfuse helpers: one client per process, one trace per agent run.

Tracing is a silent no-op when the Langfuse keys are absent.

Usage:
    from ration.observability.tracing import agent_trace, observe, flush

    with agent_trace("yield_agent", session_id=run_id, metadata={"as_of": "2025-12-01"}):
        ...  # every llm.chat() / db.query_df() call inside becomes a child observation
    flush()
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from langfuse import Langfuse, observe, propagate_attributes
from opentelemetry import trace as otel_trace

from ration.config import get_settings

__all__ = [
    "agent_trace",
    "current_trace_id",
    "enabled",
    "flush",
    "get_langfuse",
    "observe",
    "score_current_trace",
    "span",
    "trace_url",
]


def enabled() -> bool:
    """True when both Langfuse keys are set. Otherwise tracing helpers are silent no-ops."""
    s = get_settings()
    return bool(s.langfuse_public_key and s.langfuse_secret_key)


@lru_cache(maxsize=1)
def get_langfuse() -> Langfuse:
    """Shared Langfuse client, configured from Settings."""
    s = get_settings()
    s.require("langfuse_public_key", "langfuse_secret_key")
    return Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
        base_url=s.langfuse_base_url,
    )


def current_trace_id() -> str | None:
    """Id of the active trace, or None when called outside any trace."""
    if not enabled():
        return None
    return get_langfuse().get_current_trace_id()


def trace_url(trace_id: str | None = None) -> str | None:
    """Shareable Langfuse URL for a trace (the active one by default)."""
    if not enabled():
        return None
    return get_langfuse().get_trace_url(trace_id=trace_id)


@contextmanager
def agent_trace(
    name: str,
    *,
    session_id: str | None = None,
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> Iterator[Any]:
    """Open a new trace for one agent (or the planner). Yields the root observation.

    `session_id` groups the traces of one pipeline run (4-5 agents + planner).
    Call `.update(output=...)` on the yielded observation to record the result.
    """
    if not enabled():
        yield None
        return
    lf = get_langfuse()
    with (
        lf.start_as_current_observation(
            as_type="agent", name=name, input=input, metadata=metadata
        ) as root,
        propagate_attributes(
            trace_name=name,
            session_id=session_id,
            tags=tags,
            metadata={k: str(v) for k, v in (metadata or {}).items()} or None,
        ),
    ):
        yield root


@contextmanager
def span(name: str, *, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    """Child observation inside the active trace (tool call, validator, query...).

    Outside a trace it yields None and records nothing, so helpers can call it freely
    without creating orphan traces.
    """
    if not enabled() or not otel_trace.get_current_span().get_span_context().is_valid:
        yield None
        return
    with get_langfuse().start_as_current_observation(as_type=as_type, name=name, **kwargs) as obs:
        yield obs


def flush() -> None:
    """Send buffered events. Call at the end of every short-lived script."""
    if enabled():
        get_langfuse().flush()


def score_current_trace(name: str, value: float | str, comment: str | None = None) -> None:
    """Attach a score to the active trace (no-op when tracing is disabled)."""
    if enabled():
        get_langfuse().score_current_trace(name=name, value=value, comment=comment)
