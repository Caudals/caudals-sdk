"""Pydantic AI: an agent run (``run``, ``run_sync``, ``run_stream``) becomes an
``agent`` span and each function tool call a ``tool`` span. The model calls
inside come from the provider integrations (OpenAI, Anthropic, Google...)."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Dict, Optional

from .._serialize import to_jsonable
from .._tracing import Span
from ._patch import Step, get, step_wrapper, unwrap, wrap

GROUP = "pydantic_ai"
WATCH = ("pydantic_ai",)


def _model_name(agent: Any, kwargs: Dict[str, Any]) -> Optional[str]:
    model = kwargs.get("model") or get(agent, "model")
    if model is None:
        return None
    if isinstance(model, str):
        return model
    return get(model, "model_name") or type(model).__name__


def run_describe(agent: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    prompt = kwargs.get("user_prompt", args[0] if args else None)
    name = get(agent, "name") or "agent"
    attributes: Dict[str, Any] = {}
    model = _model_name(agent, kwargs)
    if model:
        attributes["model"] = model
    history = kwargs.get("message_history")
    if history:
        attributes["history_messages"] = len(history)
    return {"name": str(name), "agent": str(name), "input": to_jsonable(prompt), "attributes": attributes or None}


def _output_of(result: Any) -> Any:
    for candidate in (result, _safe(result, "result")):  # a finished stream keeps it in .result
        if candidate is None:
            continue
        for attr in ("output", "data"):
            value = _safe(candidate, attr)
            if value is not None:
                return value
    return _safe(_safe(result, "response"), "text")


def _safe(obj: Any, attr: str) -> Any:
    if obj is None:
        return None
    try:
        return getattr(obj, attr, None)
    except Exception:  # properties that raise until a stream ends
        return None


def _usage_of(result: Any) -> Any:
    usage = _safe(result, "usage")
    if usage is None or hasattr(usage, "input_tokens") or hasattr(usage, "request_tokens"):
        return usage
    if callable(usage):  # older releases: a method
        try:
            return usage()
        except Exception:
            return None
    return None


def run_finish(span: Span, result: Any) -> None:
    if result is None:
        return
    output = _output_of(result)
    if output is not None:
        span.set_output(to_jsonable(output))
    usage = _usage_of(result)
    if usage is not None:
        span.set_attribute(
            "usage",
            {
                "input_tokens": get(usage, "input_tokens") or get(usage, "request_tokens"),
                "output_tokens": get(usage, "output_tokens") or get(usage, "response_tokens"),
                "requests": get(usage, "requests"),
            },
        )


def tool_describe(toolset: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    name = kwargs.get("name", args[0] if args else None)
    tool_args = kwargs.get("tool_args", args[1] if len(args) > 1 else None)
    ctx = kwargs.get("ctx", args[2] if len(args) > 2 else None)
    return {
        "name": str(name or "tool"),
        "tool": {"name": str(name or "tool"), "call_id": get(ctx, "tool_call_id"), "arguments": to_jsonable(tool_args)},
    }


def tool_finish(span: Span, result: Any) -> None:
    span.set_tool(result=to_jsonable(result))


RUN = Step("agent", run_describe, run_finish)
TOOL = Step("tool", tool_describe, tool_finish)


def patch(module: ModuleType) -> None:
    import importlib

    def load(name: str) -> Any:
        try:
            return importlib.import_module(name)
        except Exception:
            return None

    abstract = load("pydantic_ai.agent.abstract")
    base = getattr(abstract, "AbstractAgent", None) if abstract else None
    agent_cls = getattr(module, "Agent", None)
    for cls in (base, agent_cls):
        if cls is None:
            continue
        # run_sync calls run, so one span per run
        wrap(GROUP, cls, "run", step_wrapper(RUN))
        wrap(GROUP, cls, "run_stream", step_wrapper(RUN))
    function = load("pydantic_ai.toolsets.function")
    toolset = getattr(function, "FunctionToolset", None) if function else None
    if toolset is not None:
        wrap(GROUP, toolset, "call_tool", step_wrapper(TOOL))


def unpatch() -> None:
    unwrap(GROUP)
