"""Tool-calling loop shared by every agent of the round.

One agent run = one Langfuse trace (grouped by `session_id` = the round's run id), with one
generation per LLM call (tokens + cost) and one tool observation per tool call. The final
answer must parse into the agent's Pydantic model, otherwise the model is told what is
wrong and tries again.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from ration.observability import tracing

from .llm_client import LLMClient
from .metrics import Context
from .tools import TOOLS, call_tool

MAX_ITERATIONS = 10


class AgentError(RuntimeError):
    pass


@dataclass(frozen=True)
class AgentSpec:
    name: str
    system_prompt: str
    tools: tuple[str, ...]
    output_model: type[BaseModel]
    min_tool_calls: int = 1
    metrics: tuple[str, ...] = ()  # catalog metrics this agent may compute


@dataclass
class AgentRun:
    agent: str
    output: BaseModel
    tool_log: list[dict] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float | None = None
    iterations: int = 0
    trace_id: str | None = None
    trace_url: str | None = None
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


def numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int | float):
        return [float(obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in numbers(v)]
    if isinstance(obj, list | tuple):
        return [n for v in obj for n in numbers(v)]
    return []


def ungrounded(values: list[float], sources: Any, rel_tol: float = 0.02) -> list[float]:
    """Values that cannot be found (within rounding) in any source."""
    pool = numbers(sources)
    out = []
    for v in values:
        if v in (0.0, 1.0):
            continue
        if not any(abs(v - p) <= max(0.051, rel_tol * abs(p)) for p in pool):
            out.append(v)
    return out


def quoted_numbers(output: BaseModel) -> list[float]:
    """Numbers an agent states as facts: key numbers and metric values."""
    data = output.model_dump(mode="json")
    vals: list[float] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            if "source" in o and isinstance(o.get("value"), int | float):
                vals.append(float(o["value"]))
            if "metric" in o and isinstance(o.get("value"), int | float):
                vals.append(float(o["value"]))
            for key in ("quantity", "estimated_cost_eur"):  # planner recommendations
                if isinstance(o.get(key), int | float) and not isinstance(o[key], bool):
                    vals.append(float(o[key]))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(data)
    return vals


@contextmanager
def _agent_trace(
    trace: bool, name: str, session_id: str | None, task: str, metadata: dict
) -> Iterator[Any]:
    if not trace:
        yield None
        return
    with tracing.agent_trace(
        name,
        session_id=session_id,
        input={"task": task},
        metadata=metadata,
        tags=["ration", "round2"],
    ) as root:
        yield root


def _span(trace: bool, name: str, **kwargs: Any):
    return tracing.span(name, **kwargs) if trace else nullcontext(None)


def run_agent(
    spec: AgentSpec,
    task: str,
    llm: LLMClient,
    ctx: Context,
    *,
    forced_fields: dict[str, Any] | None = None,
    session_id: str | None = None,
    trace: bool = False,
    extra_sources: Any = None,
    max_iterations: int = MAX_ITERATIONS,
) -> AgentRun:
    """Run one agent to a validated output. `extra_sources` are numbers the agent was
    given in its task (e.g. briefs for the planner) and may quote."""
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
    cost: float | None = None
    tool_log: list[dict] = []
    metadata = {
        "agent": spec.name,
        "as_of": ctx.view.as_of.isoformat(),
        "non_real_data": ctx.view.non_real_datasets(),
    }

    with _agent_trace(trace, f"ration.{spec.name}", session_id, task, metadata) as root:
        for it in range(1, max_iterations + 1):
            with _span(
                trace, f"{spec.name}.llm", as_type="generation", model=llm.model, input=messages[-1]
            ) as gen:
                try:
                    reply = llm.complete(messages, tools=tools or None)
                except Exception as exc:
                    if root is not None:
                        root.update(level="ERROR", status_message=f"{type(exc).__name__}: {exc}")
                    raise
                if gen is not None:
                    gen.update(
                        output=reply.content or [tc.name for tc in reply.tool_calls],
                        usage_details=reply.usage or None,
                        cost_details={"total": reply.cost_usd} if reply.cost_usd else None,
                    )
            for k, v in reply.usage.items():
                usage[k] = usage.get(k, 0) + v
            if reply.cost_usd is not None:
                cost = (cost or 0.0) + reply.cost_usd
            messages.append(reply.as_message())

            if reply.tool_calls:
                for tc in reply.tool_calls:
                    if tc.name not in spec.tools:
                        result = {"error": f"tool {tc.name!r} is not available to {spec.name}"}
                    elif not isinstance(tc.arguments, dict):
                        result = {"error": "tool arguments must be a JSON object"}
                    elif "_unparseable" in tc.arguments:
                        result = {
                            "error": "your tool arguments were not valid JSON: "
                            f"{tc.arguments['_unparseable']!r}"
                        }
                    elif (
                        tc.name == "compute_metric"
                        and spec.metrics
                        and tc.arguments.get("metric") not in spec.metrics
                    ):
                        result = {"error": f"metric not in your catalog: {list(spec.metrics)}"}
                    else:
                        with _span(
                            trace, f"{spec.name}.{tc.name}", as_type="tool", input=tc.arguments
                        ) as obs:
                            result = call_tool(ctx, tc.name, tc.arguments)
                            if obs is not None:
                                obs.update(output=result)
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

            ok_calls = [t for t in tool_log if "error" not in t["result"]]
            if len(ok_calls) < spec.min_tool_calls:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have not called any tool successfully. Every number must come "
                            "from a tool output: call your tools first."
                        ),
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
                        "content": (
                            f"Your answer is not valid: {exc}. Answer again with ONE JSON object "
                            "matching the schema, nothing else."
                        ),
                    }
                )
                continue

            sources = [t["result"] for t in tool_log] + [extra_sources]
            run = AgentRun(
                agent=spec.name,
                output=output,
                tool_log=tool_log,
                usage=usage,
                cost_usd=cost,
                iterations=it,
                ungrounded_numbers=ungrounded(quoted_numbers(output), sources),
            )
            if root is not None:
                root.update(
                    output=output.model_dump(mode="json"),
                    metadata={
                        "iterations": it,
                        "usage": usage,
                        "cost_usd": cost,
                        "ungrounded_numbers": run.ungrounded_numbers,
                    },
                )
                root.score_trace(
                    name="numeric_grounding", value=0.0 if run.ungrounded_numbers else 1.0
                )
                run.trace_id = tracing.current_trace_id()
                run.trace_url = tracing.trace_url(run.trace_id)
            return run

        if root is not None:
            root.update(level="ERROR", status_message="max iterations reached")
    raise AgentError(f"{spec.name}: no valid answer after {max_iterations} iterations")
