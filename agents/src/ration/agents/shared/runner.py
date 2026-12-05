"""Shared tool-calling loop for every RATION agent.

One call = one Langfuse ``agent`` observation, with one ``generation`` per LLM call
and one ``tool`` per tool call. The final answer must parse into the agent's Pydantic
output model; otherwise the model is told what is wrong and gets another iteration.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from ...llm import LLMClient
from ...observability import tracing
from .data import DataProvider
from .tools import TOOLS, call_tool

MAX_ITERATIONS = 8


class AgentError(RuntimeError):
    pass


@dataclass(frozen=True)
class AgentSpec:
    name: str
    system_prompt: str
    tools: tuple[str, ...]
    output_model: type[BaseModel]
    min_tool_calls: int = 1  # an auditor that called no tool has nothing to ground its numbers on


@dataclass
class AgentRun:
    agent: str
    output: BaseModel
    tool_log: list[dict] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    iterations: int = 0
    trace_id: str = ""
    ungrounded_numbers: list[float] = field(default_factory=list)


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str | None) -> dict:
    if not text:
        raise ValueError("empty answer")
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_RE.search(text)
        if not m:
            raise ValueError("no JSON object found in the answer") from None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("the answer must be a JSON object")
    return data


def _numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _numbers(v)]
    if isinstance(obj, (list, tuple)):
        return [n for v in obj for n in _numbers(v)]
    return []


def ungrounded(values: list[float], sources: list[Any], rel_tol: float = 0.02) -> list[float]:
    """Values that cannot be found (within rounding) in any tool output."""
    pool = _numbers(sources)
    out = []
    for v in values:
        if v in (0.0, 1.0):
            continue
        if not any(abs(v - p) <= max(0.051, rel_tol * abs(p)) for p in pool):
            out.append(v)
    return out


def run_agent(
    spec: AgentSpec,
    task: str,
    llm: LLMClient,
    dp: DataProvider,
    forced_fields: dict[str, Any] | None = None,
    max_iterations: int = MAX_ITERATIONS,
) -> AgentRun:
    forced_fields = forced_fields or {}
    schema_hint = json.dumps(spec.output_model.model_json_schema())
    messages: list[dict] = [
        {
            "role": "system",
            "content": spec.system_prompt
            + "\n\nWhen you are done, answer with ONE JSON object and nothing else, matching "
            "this JSON schema:\n" + schema_hint,
        },
        {"role": "user", "content": task},
    ]
    tools = [TOOLS[t].schema() for t in spec.tools]
    usage = {"input": 0, "output": 0, "total": 0}
    tool_log: list[dict] = []

    with tracing.observe(
        f"ration.{spec.name}",
        as_type="agent",
        input={"task": task},
        metadata={"agent": spec.name, "synthetic": dp.is_synthetic},
    ) as agent_obs:
        for it in range(1, max_iterations + 1):
            with tracing.observe(
                f"{spec.name}.llm", as_type="generation", model=llm.model, input=messages[-1]
            ) as gen:
                reply = llm.complete(messages, tools=tools or None)
                gen.update(
                    output=reply.content or [tc.name for tc in reply.tool_calls],
                    usage_details=reply.usage or None,
                )
            for k, v in reply.usage.items():
                usage[k] = usage.get(k, 0) + v
            messages.append(reply.as_message())

            if reply.tool_calls:
                for tc in reply.tool_calls:
                    if tc.name not in spec.tools:
                        result = {
                            "error": f"tool '{tc.name}' is not available to the {spec.name} agent"
                        }
                    else:
                        with tracing.observe(
                            f"{spec.name}.{tc.name}", as_type="tool", input=tc.arguments
                        ) as tool_obs:
                            result = call_tool(dp, tc.name, tc.arguments)
                            tool_obs.update(output=result)
                    tool_log.append({"tool": tc.name, "args": tc.arguments, "result": result})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(result, default=str),
                        }
                    )
                continue

            successful_calls = [t for t in tool_log if "error" not in t["result"]]
            if len(successful_calls) < spec.min_tool_calls:
                messages.append(
                    {
                        "role": "user",
                        "content": "You have not called any tool successfully. Every number must "
                        "come from a tool output: call your tools first.",
                    }
                )
                continue
            try:
                data = extract_json(reply.content)
                data.update(forced_fields)
                output = spec.output_model.model_validate(data)
            except (ValueError, ValidationError) as exc:
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your answer is not valid: {exc}. Answer again with ONE JSON "
                        "object matching the schema, nothing else.",
                    }
                )
                continue

            key_numbers = [kn.value for kn in getattr(output, "key_numbers", [])]
            run = AgentRun(
                agent=spec.name,
                output=output,
                tool_log=tool_log,
                usage=usage,
                iterations=it,
                trace_id=tracing.current_trace_id(),
                ungrounded_numbers=ungrounded(key_numbers, [t["result"] for t in tool_log]),
            )
            agent_obs.update(
                output=output.model_dump(mode="json"),
                metadata={
                    "iterations": it,
                    "usage": usage,
                    "ungrounded_numbers": run.ungrounded_numbers,
                },
            )
            tracing.score(
                f"{spec.name}.numeric_grounding", 1.0 if not run.ungrounded_numbers else 0.0
            )
            return run

        agent_obs.update(level="ERROR", status_message="max iterations reached")
    raise AgentError(f"{spec.name}: no valid answer after {max_iterations} iterations")
