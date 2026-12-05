"""Shared fixtures: one synthetic market, reused by every test module.

Generating the market takes about 40 ms, so it is cached at session scope and
treated as read-only by the tests. Anything that needs to mutate a frame copies
it first.
"""

from __future__ import annotations

import json
import threading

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
    """Fake LLM, safe to share between threads.

    `script` is either a flat list of replies (single-agent tests) or a dict mapping an agent
    name to its list of replies; the agent is found in the system prompt ("You are the <name>
    agent"). A reply is a list of (tool, args) calls, a dict (final JSON answer) or a raw string.
    """

    model = "scripted"

    def __init__(self, script: list | dict[str, list], model: str | None = None):
        self.script = (
            {k: list(v) for k, v in script.items()} if isinstance(script, dict) else list(script)
        )
        if model:
            self.model = model
        self.calls: list[list[dict]] = []
        self._lock = threading.Lock()

    def _key(self, messages):
        system = messages[0]["content"]
        for name in self.script:
            if f"You are the {name} agent" in system:
                return name
        raise AssertionError("unknown agent in system prompt")

    def complete(self, messages, tools=None, json_mode=False):
        from ration.agents.llm_client import LLMReply, ToolCallRequest

        with self._lock:
            self.calls.append(messages)
            if isinstance(self.script, dict):
                key = self._key(messages)
                step = self.script[key].pop(0)
            else:
                key = "call"
                step = self.script.pop(0)
        usage = {"input": 10, "output": 5, "total": 15}
        if isinstance(step, list):
            return LLMReply(
                content="",
                usage=usage,
                tool_calls=[
                    ToolCallRequest(id=f"{key}-{i}", name=t, arguments=a)
                    for i, (t, a) in enumerate(step)
                ],
            )
        content = step if isinstance(step, str) else json.dumps(step)
        return LLMReply(content=content, usage=usage)


@pytest.fixture
def scripted_llm():
    """Factory: scripted_llm([...replies]) -> ScriptedLLM."""
    return ScriptedLLM
