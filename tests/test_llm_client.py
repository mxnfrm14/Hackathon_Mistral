from types import SimpleNamespace

from ration.agents import llm_client
from ration.agents.llm_client import MistralLLM, default_retry_config


def test_retry_config_covers_429_5xx_and_connection_errors():
    cfg = default_retry_config()
    assert cfg.strategy == "backoff"
    assert cfg.retry_connection_errors is True
    assert {"429", "5XX"} <= set(cfg.status_codes_override)  # 5XX covers Cloudflare 520
    assert cfg.backoff.exponent > 1


def test_retry_budget_outlasts_one_request_timeout():
    # The SDK gives up once elapsed > budget: a smaller budget never retries a timeout.
    cfg = default_retry_config(timeout_ms=180_000)
    assert cfg.backoff.max_elapsed_time > 180_000


def test_round2_client_uses_the_same_retries_and_timeout(monkeypatch):
    from ration.agents.round2 import llm_client as r2
    from ration.config import get_settings

    monkeypatch.setenv("MISTRAL_TIMEOUT_MS", "4321")
    get_settings.cache_clear()
    seen = {}

    def complete(**kw):
        seen.update(kw)
        msg = SimpleNamespace(content="hi", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None, model="m")

    fake = SimpleNamespace(chat=SimpleNamespace(complete=complete))
    monkeypatch.setattr(r2, "get_mistral", lambda: fake)
    try:
        r2.MistralLLM(model="m").complete([{"role": "user", "content": "x"}])
    finally:
        get_settings.cache_clear()
    assert seen["timeout_ms"] == 4321
    assert "5XX" in seen["retries"].status_codes_override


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


def test_describe_error_drops_the_http_body():
    import httpx
    from mistralai.client.errors import SDKError

    from ration.agents.llm_client import describe_error

    body = '{"title":"Error 520: Web server is returning an unknown error","footer":"x"}' * 20
    exc = SDKError("API error occurred", httpx.Response(520, text=body))
    line = describe_error(exc)
    assert line.startswith("Mistral API error 520") and "retries" in line
    assert "footer" not in line and len(line) < 120
    assert describe_error(SDKError("x", httpx.Response(429, text="{}"))).startswith(
        "Mistral API error 429: rate limit"
    )
    assert describe_error(TimeoutError("mistral timed out")) == "TimeoutError: mistral timed out"
    assert describe_error(TimeoutError()) == "TimeoutError"
