"""CrewAI: a crew's kickoff becomes a ``chain`` span, each task a ``chain``
span, each agent's work an ``agent`` span and each tool run a ``tool`` span.
The model calls inside come from the provider integrations (OpenAI,
Anthropic, LiteLLM...), nested under the agent that made them."""

from __future__ import annotations

import json
from types import ModuleType
from typing import Any, Dict, Optional

from .._serialize import to_jsonable
from .._tracing import Span, get_current_span
from ._patch import Step, get, step_wrapper, unwrap, wrap

GROUP = "crewai"
WATCH = ("crewai",)


def _short(text: Any, size: int = 60) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= size else value[: size - 1] + "…"


def _raw(result: Any) -> Any:
    raw = get(result, "raw")
    if isinstance(raw, str):
        return raw
    return to_jsonable(result)


def crew_describe(crew: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    inputs = kwargs.get("inputs", args[0] if args else None)
    name = get(crew, "name") or "crew"
    agents = [get(a, "role") for a in get(crew, "agents") or []]
    return {
        "name": "crew %s" % name if name != "crew" else "crew",
        "input": to_jsonable(inputs) if inputs is not None else None,
        "attributes": {"agents": agents, "process": str(getattr(get(crew, "process"), "value", get(crew, "process")) or "")},
    }


def crew_finish(span: Span, result: Any) -> None:
    span.set_output(_raw(result))
    usage = get(result, "token_usage")
    if usage is not None:
        span.set_attribute(
            "token_usage",
            {k: get(usage, k) for k in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens", "total_tokens")},
        )


def task_describe(task: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    agent = kwargs.get("agent", args[0] if args else None) or get(task, "agent")
    label = get(task, "name") or _short(get(task, "description"))
    return {
        "name": "task %s" % label,
        "input": get(task, "description"),
        "attributes": {"expected_output": get(task, "expected_output"), "agent": get(agent, "role")},
    }


def task_finish(span: Span, result: Any) -> None:
    span.set_output(_raw(result))


def agent_describe(agent: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    task = kwargs.get("task", args[0] if args else None)
    role = get(agent, "role") or "agent"
    model = get(agent, "llm", "model")
    attributes: Dict[str, Any] = {"goal": get(agent, "goal")}
    if model:
        attributes["model"] = str(model)
    return {
        "name": str(role),
        "agent": str(role),
        "input": get(task, "description") if task is not None else to_jsonable(kwargs.get("messages", args[0] if args else None)),
        "attributes": attributes,
    }


def agent_finish(span: Span, result: Any) -> None:
    span.set_output(_raw(result) if not isinstance(result, str) else result)


def tool_describe(tool: Any, args: tuple, kwargs: dict) -> Optional[Dict[str, Any]]:
    name = str(get(tool, "name") or type(tool).__name__)
    current = get_current_span()
    if current is not None and current.kind == "tool" and current.name == name and not current.ended:
        return None  # BaseTool.run inside CrewStructuredTool.invoke: one span
    if "input" in kwargs and not args:  # CrewStructuredTool.invoke(input=..., config=...)
        arguments: Any = kwargs["input"]
    elif args and len(args) <= 2 and isinstance(args[0], (dict, str)) and _is_structured(tool):
        arguments = args[0]
    else:
        arguments = {k: v for k, v in kwargs.items() if k != "config"}
        if args:
            arguments = {"args": list(args), **arguments} if arguments else (args[0] if len(args) == 1 else list(args))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    return {"name": name, "tool": {"name": name, "arguments": to_jsonable(arguments)}}


def _is_structured(tool: Any) -> bool:
    return type(tool).__name__ == "CrewStructuredTool"


def tool_finish(span: Span, result: Any) -> None:
    span.set_tool(result=to_jsonable(result))


CREW = Step("chain", crew_describe, crew_finish)
TASK = Step("chain", task_describe, task_finish)
AGENT = Step("agent", agent_describe, agent_finish)
TOOL = Step("tool", tool_describe, tool_finish)


def patch(module: ModuleType) -> None:
    import importlib

    def load(name: str) -> Optional[Any]:
        try:
            return importlib.import_module(name)
        except Exception:
            return None

    crew_cls = getattr(module, "Crew", None)
    if crew_cls is not None:
        wrap(GROUP, crew_cls, "kickoff", step_wrapper(CREW))
        wrap(GROUP, crew_cls, "akickoff", step_wrapper(CREW))
    task_cls = getattr(module, "Task", None)
    if task_cls is not None:
        # _execute_core runs a task for execute_sync and execute_async alike
        if not wrap(GROUP, task_cls, "_execute_core", step_wrapper(TASK)):
            wrap(GROUP, task_cls, "execute_sync", step_wrapper(TASK))
        wrap(GROUP, task_cls, "_aexecute_core", step_wrapper(TASK))
    agent_cls = getattr(module, "Agent", None)
    if agent_cls is not None:
        wrap(GROUP, agent_cls, "execute_task", step_wrapper(AGENT))
        wrap(GROUP, agent_cls, "aexecute_task", step_wrapper(AGENT))
        wrap(GROUP, agent_cls, "kickoff", step_wrapper(AGENT))
        wrap(GROUP, agent_cls, "kickoff_async", step_wrapper(AGENT))
    # agents call CrewStructuredTool.invoke when they parse ReAct text, and
    # BaseTool.run when the model calls tools natively
    tools = load("crewai.tools.base_tool") or load("crewai.tools")
    tool_cls = getattr(tools, "BaseTool", None) if tools else None
    if tool_cls is not None:
        wrap(GROUP, tool_cls, "run", step_wrapper(TOOL))
        wrap(GROUP, tool_cls, "arun", step_wrapper(TOOL))
    structured = load("crewai.tools.structured_tool")
    structured_cls = getattr(structured, "CrewStructuredTool", None) if structured else None
    if structured_cls is not None:
        wrap(GROUP, structured_cls, "invoke", step_wrapper(TOOL))
        wrap(GROUP, structured_cls, "ainvoke", step_wrapper(TOOL))


def unpatch() -> None:
    unwrap(GROUP)
