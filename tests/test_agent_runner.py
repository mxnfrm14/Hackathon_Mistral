from __future__ import annotations

import threading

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


def test_cost_is_summed_when_prices_are_set(monkeypatch):
    from ration.config import get_settings

    monkeypatch.setenv("MISTRAL_MODEL", "scripted")
    monkeypatch.setenv("MISTRAL_PRICE_INPUT_PER_MTOK", "1000000")
    monkeypatch.setenv("MISTRAL_PRICE_OUTPUT_PER_MTOK", "2000000")
    get_settings.cache_clear()
    try:
        run = _run([[("add", {"a": 2, "b": 3})], GOOD])
    finally:
        get_settings.cache_clear()
    # 2 calls x (10 input tokens x $1/token + 5 output tokens x $2/token)
    assert run.cost_usd == pytest.approx(40.0)


def test_cost_is_none_without_prices(monkeypatch):
    from ration.config import get_settings

    monkeypatch.setenv("MISTRAL_PRICE_INPUT_PER_MTOK", "")
    monkeypatch.setenv("MISTRAL_PRICE_OUTPUT_PER_MTOK", "")
    get_settings.cache_clear()
    try:
        run = _run([[("add", {"a": 2, "b": 3})], GOOD])
    finally:
        get_settings.cache_clear()
    assert run.cost_usd is None


def test_scripted_by_name_in_parallel_threads(scripted_llm):
    llm = scripted_llm(
        {
            "alpha": [[("add", {"a": 1, "b": 1})], {"answer": "A"}],
            "beta": [[("add", {"a": 2, "b": 2})], {"answer": "B"}],
        }
    )
    results = {}

    def work(name):
        spec = AgentSpec(name, f"You are the {name} agent.", ("add",), Out)
        results[name] = run_agent(spec, "t", llm, REGISTRY, None, session_id="s")

    threads = [threading.Thread(target=work, args=(n,)) for n in ("alpha", "beta")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results["alpha"].output.answer == "A"
    assert results["alpha"].tool_log[0]["result"] == {"sum": 2}
    assert results["beta"].output.answer == "B"
    assert results["beta"].tool_log[0]["result"] == {"sum": 4}


def test_llm_exception_marks_root_error_and_propagates(monkeypatch):
    from ration.agents import runner

    class Obs:
        def __init__(self):
            self.updates = []

        def update(self, **kw):
            self.updates.append(kw)

    obs = Obs()

    @__import__("contextlib").contextmanager
    def fake_trace(*a, **k):
        yield obs

    monkeypatch.setattr(runner, "agent_trace", fake_trace)

    class Boom:
        model = "boom"

        def complete(self, *a, **k):
            raise RuntimeError("api down")

    from ration.agents.round1 import ROUND1_SPECS
    from ration.agents.tools import ROUND1_TOOLS

    spec = next(iter(ROUND1_SPECS.values()))
    with pytest.raises(RuntimeError):
        runner.run_agent(spec, "t", Boom(), ROUND1_TOOLS, None, session_id="s")
    assert obs.updates[-1]["level"] == "ERROR"
    assert "api down" in obs.updates[-1]["status_message"]


def test_unexpected_tool_exception_goes_back_to_the_model():
    from ration.agents.runner import Tool, call_tool

    def explode(ctx):
        raise ConnectionError("clickhouse down")

    registry = {"explode": Tool("explode", "d", {"type": "object", "properties": {}}, explode)}
    assert call_tool(registry, None, "explode", {}) == {"error": "ConnectionError: clickhouse down"}
    assert "not valid JSON" in call_tool(registry, None, "explode", {"_unparseable": "{a"})["error"]
    assert "error" in call_tool(registry, None, "explode", None)
