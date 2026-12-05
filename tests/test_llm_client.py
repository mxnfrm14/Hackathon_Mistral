from types import SimpleNamespace

from ration.agents import llm_client
from ration.agents.llm_client import MistralLLM, default_retry_config


def test_retry_config_covers_429_5xx_and_connection_errors():
    cfg = default_retry_config()
    assert cfg.strategy == "backoff"
    assert cfg.retry_connection_errors is True
    assert {"429", "500", "503"} <= set(cfg.status_codes_override)
    assert cfg.backoff.exponent > 1


def test_complete_passes_retries_and_configurable_timeout(monkeypatch):
    from ration.config import get_settings

    monkeypatch.setenv("MISTRAL_TIMEOUT_MS", "123456")
    get_settings.cache_clear()
    seen = {}

    def complete(**kw):
        seen.update(kw)
        msg = SimpleNamespace(content="hi", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None, model="m")

    fake = SimpleNamespace(chat=SimpleNamespace(complete=complete))
    monkeypatch.setattr(llm_client, "get_mistral", lambda: fake)
    try:
        MistralLLM(model="m").complete([{"role": "user", "content": "x"}])
    finally:
        get_settings.cache_clear()
    assert seen["timeout_ms"] == 123456
    assert seen["retries"].strategy == "backoff"


def test_default_timeout_is_180s(monkeypatch):
    from ration.config import get_settings

    monkeypatch.delenv("MISTRAL_TIMEOUT_MS", raising=False)
    get_settings.cache_clear()
    try:
        assert get_settings().mistral_timeout_ms == 180_000
    finally:
        get_settings.cache_clear()
