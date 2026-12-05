"""Shared fixtures: one synthetic market, reused by every test module.

Generating the market takes about 40 ms, so it is cached at session scope and
treated as read-only by the tests. Anything that needs to mutate a frame copies
it first.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ration.backtest.truth import TruthStore
from ration.synth.generate_market import GeneratorParams, generate_market


@pytest.fixture(scope="session")
def params() -> GeneratorParams:
    return GeneratorParams()


@pytest.fixture(scope="session")
def market(params: GeneratorParams) -> pd.DataFrame:
    return generate_market(params)


@pytest.fixture
def store(market: pd.DataFrame) -> TruthStore:
    # A fresh store per test: the cursor and the served watermark are mutable.
    return TruthStore(market.copy())


class ScriptedLLM:
    """Fake LLM. `script` is a list of replies in order; each reply is either a list of
    (tool, args) calls, a dict (serialised as the final JSON answer), or a raw string."""

    model = "scripted"

    def __init__(self, script: list):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def complete(self, messages, tools=None, json_mode=False):
        from ration.agents.llm_client import LLMReply, ToolCallRequest

        self.calls.append(messages)
        step = self.script.pop(0)
        usage = {"input": 10, "output": 5, "total": 15}
        if isinstance(step, list):
            return LLMReply(
                content="",
                usage=usage,
                tool_calls=[
                    ToolCallRequest(id=f"call-{i}", name=t, arguments=a)
                    for i, (t, a) in enumerate(step)
                ],
            )
        content = step if isinstance(step, str) else json.dumps(step)
        return LLMReply(content=content, usage=usage)


@pytest.fixture
def scripted_llm():
    """Factory: scripted_llm([...replies]) -> ScriptedLLM."""
    return ScriptedLLM
