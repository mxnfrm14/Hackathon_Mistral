from ration.config import get_settings
from ration.observability.tracing import (
    agent_trace,
    current_trace_id,
    enabled,
    flush,
    score_current_trace,
    span,
    trace_url,
)


def test_noop_without_keys(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    get_settings.cache_clear()
    try:
        assert not enabled()
        with agent_trace("x") as root:
            assert root is None
            with span("child", as_type="tool") as obs:
                assert obs is None
            assert current_trace_id() is None
            assert trace_url() is None
            score_current_trace("s", 1.0)
        flush()
    finally:
        get_settings.cache_clear()
