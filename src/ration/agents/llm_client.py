"""LLM client interface and the Mistral adapter used by the agent runner."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from mistralai.client.utils import BackoffStrategy, RetryConfig

from ration.config import get_settings
from ration.llm import get_mistral, text

# "5XX" is the SDK's range syntax: it also covers Cloudflare's 520-527, seen live on 2026-12-05.
RETRY_STATUS_CODES = ["429", "5XX"]


def default_retry_config(timeout_ms: int = 180_000) -> RetryConfig:
    """SDK-level retry: exponential backoff (1 s -> 20 s) on 429/5xx and connection errors.

    The SDK stops retrying once the elapsed time exceeds the budget, so the budget must be
    larger than one request timeout or a timed-out request is never retried.
    """
    return RetryConfig(
        "backoff",
        BackoffStrategy(
            initial_interval=1_000,
            max_interval=20_000,
            exponent=2.0,
            max_elapsed_time=2 * timeout_ms + 60_000,
        ),
        retry_connection_errors=True,
        status_codes_override=RETRY_STATUS_CODES,
    )


def describe_error(exc: BaseException) -> str:
    """One readable line for a failed call, safe to show to the merchant.

    An SDK error carries the whole HTTP body (a page of Cloudflare JSON for a 520): keep the
    status and what it means, drop the body. The full error stays in the Langfuse trace.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "raw_response", None), "status_code", None)
    if isinstance(status, int):
        if status == 429:
            why = "rate limit reached"
        elif 520 <= status <= 527:
            why = "the Mistral API returned an unreadable response (Cloudflare)"
        elif status >= 500:
            why = "the Mistral API had a server error"
        else:
            why = "the request was refused"
        retried = ", still failing after retries" if status == 429 or status >= 500 else ""
        return f"Mistral API error {status}: {why}{retried}"
    first_line = (str(exc).strip().splitlines() or [""])[0]
    return f"{type(exc).__name__}: {first_line[:200]}".rstrip(": ")


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMReply:
    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""

    def as_message(self) -> dict:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in self.tool_calls
            ]
        return msg


class LLMClient(Protocol):
    model: str

    def complete(
        self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False
    ) -> LLMReply: ...


class MistralLLM:
    """Thin adapter over the Mistral SDK (client from `ration.llm.get_mistral`)."""

    def __init__(
        self, model: str | None = None, temperature: float = 0.2, timeout_ms: int | None = None
    ):
        settings = get_settings()
        self.model = model or settings.mistral_model
        self.temperature = temperature
        self.timeout_ms = timeout_ms if timeout_ms is not None else settings.mistral_timeout_ms

    def complete(
        self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False
    ) -> LLMReply:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "timeout_ms": self.timeout_ms,
            "retries": default_retry_config(self.timeout_ms),
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        res = get_mistral().chat.complete(**kwargs)
        msg = res.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            args = tc.function.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args else {}
                except json.JSONDecodeError:
                    args = {"_unparseable": args}
            calls.append(
                ToolCallRequest(id=tc.id or tc.function.name, name=tc.function.name, arguments=args)
            )
        usage = {}
        if res.usage:
            usage = {
                "input": res.usage.prompt_tokens or 0,
                "output": res.usage.completion_tokens or 0,
                "total": res.usage.total_tokens or 0,
            }
        return LLMReply(
            content=text(res), tool_calls=calls, usage=usage, model=res.model or self.model
        )
