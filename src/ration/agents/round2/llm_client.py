"""LLM interface used by the agent runner, and its Mistral adapter.

The adapter reuses the shared Mistral client and settings (`ration.llm`), so the model id,
API key and token prices are configured in one place. Tests use a scripted fake instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from ration.agents.llm_client import default_retry_config
from ration.config import get_settings
from ration.llm import compute_cost, get_mistral, text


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
    cost_usd: float | None = None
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

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply: ...


class MistralLLM:
    """Mistral Large (MISTRAL_MODEL) with tool calling."""

    def __init__(
        self, model: str | None = None, temperature: float = 0.2, timeout_ms: int | None = None
    ):
        self.settings = get_settings()
        self.model = model or self.settings.mistral_model
        self.temperature = temperature
        # MISTRAL_TIMEOUT_MS, like round 1: one setting for every agent chat call.
        self.timeout_ms = timeout_ms if timeout_ms is not None else self.settings.mistral_timeout_ms

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "timeout_ms": self.timeout_ms,
            "retries": default_retry_config(),  # backoff on 429/5xx, shared with round 1
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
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
        usage: dict[str, int] = {}
        cost = None
        if res.usage:
            pin, pout = res.usage.prompt_tokens or 0, res.usage.completion_tokens or 0
            usage = {"input": pin, "output": pout, "total": pin + pout}
            c = compute_cost(pin, pout, self.settings, self.model)
            cost = c["total"] if c else None
        return LLMReply(
            content=text(res),
            tool_calls=calls,
            usage=usage,
            cost_usd=cost,
            model=res.model or self.model,
        )
