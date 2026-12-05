"""Shared tool-calling loop for every RATION agent.

One call = one Langfuse ``agent`` observation, with one ``generation`` per LLM call
and one ``tool`` per tool call. The final answer must parse into the agent's Pydantic
output model; otherwise the model is told what is wrong and gets another iteration.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from ration.agents.llm_client import LLMClient, describe_error
from ration.config import get_settings
from ration.llm import compute_cost
from ration.observability.tracing import (
    agent_trace,
    current_trace_id,
    score_current_trace,
    span,
)

MAX_ITERATIONS = 12  # the events agent alone needs about 8 tool turns before answering


class AgentError(RuntimeError):
    """An agent that produced no valid output. Carries what it spent before failing."""

    def __init__(
        self,
        message: str,
        *,
        usage: dict[str, int] | None = None,
        cost_usd: float | None = None,
        trace_id: str | None = None,
    ):
        super().__init__(message)
        self.usage = usage or {}
        self.cost_usd = cost_usd
        self.trace_id = trace_id


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]  # called as fn(ctx, **arguments)

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def call_tool(registry: dict[str, Tool], ctx: Any, name: str, args: dict[str, Any]) -> dict:
    """Run a tool; unknown names and bad arguments come back as {"error": ...} for the model."""
    tool = registry.get(name)
    if tool is None:
        return {"error": f"unknown tool '{name}'. Available tools: {sorted(registry)}"}
    if not isinstance(args, dict):
        return {"error": "tool arguments must be a JSON object"}
    if "_unparseable" in args:
        return {"error": f"your tool arguments were not valid JSON: {args['_unparseable']!r}"}
    try:
        return tool.fn(ctx, **args)
    except (ValueError, KeyError, TypeError) as exc:
        return {"error": str(exc)}
    except Exception as exc:  # a transient DB error must not kill the agent and its spend
        return {"error": f"{type(exc).__name__}: {exc}"}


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
    trace_id: str | None = None
    ungrounded_numbers: list[float] = field(default_factory=list)
    cost_usd: float | None = None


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
    registry: dict[str, Tool],
    ctx: Any,
    *,
    session_id: str,
    forced_fields: dict[str, Any] | None = None,
    max_iterations: int = MAX_ITERATIONS,
    output_check: Callable[[BaseModel], str | None] | None = None,
) -> AgentRun:
    """`output_check` is a deterministic rule on a schema-valid answer: it returns what is
    wrong (sent back to the model like a validation error) or None."""
    forced_fields = forced_fields or {}
    settings = get_settings()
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
    tools = [registry[t].schema() for t in spec.tools]
    usage = {"input": 0, "output": 0, "total": 0}
    tool_log: list[dict] = []
    costs: list[float] = []

    with agent_trace(
        f"ration.{spec.name}", session_id=session_id, input={"task": task}
    ) as agent_obs:

        def update_root(**kw: Any) -> None:
            if agent_obs is not None:
                agent_obs.update(**kw)

        for it in range(1, max_iterations + 1):
            with span(
                f"{spec.name}.llm", as_type="generation", model=llm.model, input=messages
            ) as gen:
                try:
                    reply = llm.complete(messages, tools=tools or None)
                except Exception as exc:
                    update_root(level="ERROR", status_message=f"{type(exc).__name__}: {exc}")
                    raise AgentError(
                        f"{spec.name}: {describe_error(exc)}",
                        usage=usage,
                        cost_usd=sum(costs) if costs else None,
                        trace_id=current_trace_id(),
                    ) from exc
                cost = compute_cost(
                    reply.usage.get("input", 0), reply.usage.get("output", 0), settings, llm.model
                )
                if cost is not None:
                    costs.append(cost["total"])
                if gen is not None:
                    gen.update(
                        output=reply.content or [tc.name for tc in reply.tool_calls],
                        usage_details=reply.usage or None,
                        cost_details=cost,
                    )
            for k, v in reply.usage.items():
                usage[k] = usage.get(k, 0) + v
            messages.append(reply.as_message())

            if reply.tool_calls:
                for tc in reply.tool_calls:
                    if tc.name not in spec.tools:
                        result = {
                            "error": f"tool '{tc.name}' is not available to the {spec.name} agent."
                            f" Available tools: {list(spec.tools)}"
                        }
                    else:
                        with span(
                            f"{spec.name}.{tc.name}", as_type="tool", input=tc.arguments
                        ) as tool_obs:
                            result = call_tool(registry, ctx, tc.name, tc.arguments)
                            if tool_obs is not None:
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
                problem = output_check(output) if output_check else None
                if problem:
                    raise ValueError(problem)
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
                trace_id=current_trace_id(),
                ungrounded_numbers=ungrounded(key_numbers, [t["result"] for t in tool_log]),
                cost_usd=sum(costs) if costs else None,
            )
            update_root(
                output=output.model_dump(mode="json"),
                metadata={
                    "iterations": it,
                    "usage": usage,
                    "cost_usd": run.cost_usd,
                    "ungrounded_numbers": run.ungrounded_numbers,
                },
            )
            score_current_trace(
                f"{spec.name}.numeric_grounding", 1.0 if not run.ungrounded_numbers else 0.0
            )
            return run

        update_root(level="ERROR", status_message="max iterations reached")
        failed_trace_id = current_trace_id()
    raise AgentError(
        f"{spec.name}: no valid answer after {max_iterations} iterations",
        usage=usage,
        cost_usd=sum(costs) if costs else None,
        trace_id=failed_trace_id,
    )
