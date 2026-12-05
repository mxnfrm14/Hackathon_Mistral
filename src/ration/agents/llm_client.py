"""LLM client interface and the Mistral adapter used by the agent runner."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from ration.config import get_settings
from ration.llm import get_mistral, text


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
        self, model: str | None = None, temperature: float = 0.2, timeout_ms: int = 60_000
    ):
        self.model = model or get_settings().mistral_model
        self.temperature = temperature
        self.timeout_ms = timeout_ms

    def complete(
        self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False
    ) -> LLMReply:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "timeout_ms": self.timeout_ms,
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
