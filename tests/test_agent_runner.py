from __future__ import annotations

import pytest
from pydantic import BaseModel

from ration.agents.runner import AgentError, AgentSpec, Tool, run_agent
from ration.agents.schemas import KeyNumber


class Out(BaseModel):
    answer: str
    key_numbers: list[KeyNumber] = []


def _add(ctx, a, b):
    return {"sum": a + b}


def _boom(ctx, a):
    raise ValueError("bad value")


REGISTRY = {
    "add": Tool(
        "add",
        "Add two numbers",
        {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
        _add,
    ),
    "boom": Tool("boom", "Always fails", {"type": "object", "properties": {}}, _boom),
}
SPEC = AgentSpec("toy", "You are the toy agent.", ("add", "boom"), Out)
_LLM = None
GOOD = {"answer": "x", "key_numbers": [{"label": "s", "value": 5, "source": "add"}]}


@pytest.fixture(autouse=True)
def _bind_llm(scripted_llm):
    global _LLM
    _LLM = scripted_llm


def _run(script, **kw):
    return run_agent(SPEC, "task", _LLM(script), REGISTRY, None, session_id="s", **kw)


def test_runs_tool_then_returns_validated_output():
    run = _run([[("add", {"a": 2, "b": 3})], GOOD])
    assert run.output.answer == "x"
    assert run.tool_log[0]["result"] == {"sum": 5}
    assert run.ungrounded_numbers == []
    assert run.iterations == 2
    assert run.usage["total"] == 30
    assert run.cost_usd is None or run.cost_usd >= 0


def test_ungrounded_number_is_flagged():
    bad = {"answer": "x", "key_numbers": [{"label": "s", "value": 42, "source": "add"}]}
    run = _run([[("add", {"a": 2, "b": 3})], bad])
    assert run.ungrounded_numbers == [42.0]


def test_invalid_json_is_retried():
    run = _run([[("add", {"a": 2, "b": 3})], "not json", GOOD])
    assert run.iterations == 3


def test_unknown_tool_returns_error_to_model():
    run = _run([[("nope", {})], [("add", {"a": 1, "b": 1})], GOOD])
    assert "error" in run.tool_log[0]["result"]


def test_max_iterations_raises_agent_error():
    with pytest.raises(AgentError):
        _run([[("add", {"a": 1, "b": 1})]] * 3, max_iterations=3)


def test_tool_value_error_becomes_error_result():
    run = _run([[("boom", {"a": 1})], [("add", {"a": 1, "b": 1})], GOOD])
    assert run.tool_log[0]["result"] == {"error": "bad value"}
