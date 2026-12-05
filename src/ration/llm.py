"""Mistral access with automatic Langfuse tracing (tokens + cost per call).

Usage:
    from ration import llm

    response = llm.chat([{"role": "user", "content": "..."}], name="yield_agent.reason")
    text = response.choices[0].message.content
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from mistralai.client import Mistral

from ration.config import Settings, get_settings
from ration.observability.tracing import get_langfuse

__all__ = ["chat", "compute_cost", "get_mistral", "text"]


@lru_cache(maxsize=1)
def get_mistral() -> Mistral:
    s = get_settings()
    s.require("mistral_api_key")
    return Mistral(api_key=s.mistral_api_key)


def compute_cost(
    prompt_tokens: int, completion_tokens: int, settings: Settings, model: str | None = None
) -> dict[str, float] | None:
    """Cost in USD from the configured per-million-token prices.

    None if prices are unset, or if `model` is not MISTRAL_MODEL (the prices belong to it).
    """
    p_in, p_out = settings.mistral_price_input_per_mtok, settings.mistral_price_output_per_mtok
    if p_in is None or p_out is None or (model is not None and model != settings.mistral_model):
        return None
    cost_in = prompt_tokens * p_in / 1_000_000
    cost_out = completion_tokens * p_out / 1_000_000
    return {"input": cost_in, "output": cost_out, "total": cost_in + cost_out}


def text(response: Any) -> str:
    """Final answer text of a chat response, without the reasoning (ThinkChunk) parts.

    Reasoning models such as Mistral Large 4 return a list of chunks instead of a string.
    """
    content = response.choices[0].message.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(chunk.text for chunk in content if getattr(chunk, "type", None) == "text")


def chat(
    messages: list[dict[str, Any]],
    *,
    name: str = "mistral.chat",
    model: str | None = None,
    **kwargs: Any,
) -> Any:
    """Call Mistral chat completion and record it as a Langfuse generation.

    Extra kwargs (temperature, tools, tool_choice, response_format, reasoning_effort...) are
    passed to `client.chat.complete` unchanged. Returns the raw Mistral response; use
    `text(response)` for the answer. Large 4 reasons before answering, so leave `max_tokens`
    room for it or lower `reasoning_effort`.
    """
    s = get_settings()
    model = model or s.mistral_model
    params = {
        k: v
        for k, v in kwargs.items()
        if k in ("temperature", "max_tokens", "top_p", "reasoning_effort")
    }
    with get_langfuse().start_as_current_observation(
        as_type="generation", name=name, model=model, input=messages, model_parameters=params
    ) as gen:
        response = get_mistral().chat.complete(model=model, messages=messages, **kwargs)
        usage = response.usage
        prompt_t, completion_t = usage.prompt_tokens or 0, usage.completion_tokens or 0
        message = response.choices[0].message
        gen.update(
            output=message.model_dump(exclude_none=True),
            usage_details={
                "input": prompt_t,
                "output": completion_t,
                "total": prompt_t + completion_t,
            },
            cost_details=compute_cost(prompt_t, completion_t, s, model),
        )
        return response
