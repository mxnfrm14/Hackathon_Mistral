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

__all__ = ["chat", "compute_cost", "get_mistral"]


@lru_cache(maxsize=1)
def get_mistral() -> Mistral:
    s = get_settings()
    s.require("mistral_api_key")
    return Mistral(api_key=s.mistral_api_key)


def compute_cost(
    prompt_tokens: int, completion_tokens: int, settings: Settings
) -> dict[str, float] | None:
    """Cost in EUR from the configured per-million-token prices, or None if unset."""
    p_in, p_out = settings.mistral_price_input_per_mtok, settings.mistral_price_output_per_mtok
    if p_in is None or p_out is None:
        return None
    cost_in = prompt_tokens * p_in / 1_000_000
    cost_out = completion_tokens * p_out / 1_000_000
    return {"input": cost_in, "output": cost_out, "total": cost_in + cost_out}


def chat(
    messages: list[dict[str, Any]],
    *,
    name: str = "mistral.chat",
    model: str | None = None,
    **kwargs: Any,
) -> Any:
    """Call Mistral chat completion and record it as a Langfuse generation.

    Extra kwargs (temperature, tools, tool_choice, response_format, random_seed...) are
    passed to `client.chat.complete` unchanged. Returns the raw Mistral response.
    """
    s = get_settings()
    model = model or s.mistral_model
    params = {k: v for k, v in kwargs.items() if k in ("temperature", "max_tokens", "top_p")}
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
            cost_details=compute_cost(prompt_t, completion_t, s),
        )
        return response
