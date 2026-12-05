import json
from datetime import date

import pytest

from ration.agents.shared.data import SyntheticDataProvider
from ration.llm import LLMReply, ToolCallRequest

AS_OF = date(2026, 12, 7)


@pytest.fixture
def dp():
    return SyntheticDataProvider(AS_OF)


class ScriptedLLM:
    """Fake LLM. ``script`` maps an agent name (found in the system prompt) to a list of
    replies; each reply is either a list of (tool, args) calls or a final dict."""

    model = "scripted"

    def __init__(self, script: dict[str, list]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple[str, list[dict]]] = []

    def _agent(self, messages):
        system = messages[0]["content"]
        for name in self.script:
            if f"You are the {name} agent" in system or f"You are the {name} of" in system:
                return name
        raise AssertionError("unknown agent in system prompt")

    def complete(self, messages, tools=None, json_mode=False):
        name = self._agent(messages)
        self.calls.append((name, messages))
        step = self.script[name].pop(0)
        if isinstance(step, list):
            return LLMReply(
                content="",
                usage={"input": 10, "output": 5, "total": 15},
                tool_calls=[
                    ToolCallRequest(id=f"{name}-{i}", name=t, arguments=a)
                    for i, (t, a) in enumerate(step)
                ],
            )
        return LLMReply(content=json.dumps(step), usage={"input": 10, "output": 5, "total": 15})
