"""OpenAI Agents SDK: a tracing processor added next to the SDK's own, so
every agent run, model call, tool call, handoff and guardrail is sent to
Caudals. The SDK's tracing must be on (it is by default).

The SDK's trace becomes a Caudals trace with the same id and its ``group_id``
as the session; when a Caudals trace is already open (``caudals.trace``), the
run becomes a span inside it. Agents map to ``agent`` spans, model calls to
``llm``, function tools to ``tool``, handoffs to ``handoff`` (and the parent
agent span records ``handoff_to``), guardrails to ``guardrail``.

Without auto-instrumentation::

    from agents import add_trace_processor
    from caudals.integrations.openai_agents import CaudalsTracingProcessor
    add_trace_processor(CaudalsTracingProcessor())
"""

from __future__ import annotations

import json
import threading
from types import ModuleType
from typing import Any, Dict, List, Optional

from .._log import logger
from .._sdk import get_sdk
from .._serialize import to_jsonable
from .._tracing import UNSET, Span, Trace, _Frame, get_current_trace, restore_current, set_current, start_span
from ._patch import get, tracing_on

GROUP = "openai_agents"
WATCH = ("agents",)

_KINDS = {
    "agent": "agent",
    "generation": "llm",
    "response": "llm",
    "function": "tool",
    "handoff": "handoff",
    "guardrail": "guardrail",
    "custom": "function",
    "mcp_tools": "function",
    "transcription": "llm",
    "speech": "llm",
    "speech_group": "function",
    "task": "chain",
    "turn": "chain",
}


class _TraceState:
    __slots__ = ("trace", "wrapper", "first_input", "last_output")

    def __init__(self, trace: Trace, wrapper: Optional[Span]) -> None:
        self.trace = trace
        self.wrapper = wrapper  # set when the run nests inside an open Caudals trace
        self.first_input: Any = None
        self.last_output: Any = None


class _SpanState:
    __slots__ = ("span", "frame", "previous", "trace_id")

    def __init__(self, span: Span, trace_id: str) -> None:
        self.span = span
        self.trace_id = trace_id
        self.frame: Optional[_Frame] = None
        self.previous: Optional[_Frame] = None


def _usage(usage: Any) -> Dict[str, Any]:
    if not usage:
        return {}
    out = {
        "input_tokens": get(usage, "input_tokens"),
        "output_tokens": get(usage, "output_tokens"),
        "cached_input_tokens": get(usage, "input_tokens_details", "cached_tokens"),
        "reasoning_tokens": get(usage, "output_tokens_details", "reasoning_tokens"),
    }
    return {k: v for k, v in out.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return to_jsonable(value)


def response_message(response: Any) -> Any:
    """A Responses API result as one assistant message."""
    items = get(response, "output") or []
    texts: List[str] = []
    calls = []
    for item in items:
        kind = get(item, "type")
        if kind == "message":
            for part in get(item, "content") or []:
                text = get(part, "text")
                if isinstance(text, str):
                    texts.append(text)
        elif kind in ("function_call", "custom_tool_call"):
            calls.append({"id": get(item, "call_id"), "name": get(item, "name"), "arguments": _arguments(get(item, "arguments") or get(item, "input"))})
    if not texts and not calls:
        return to_jsonable(items) if items else None
    message: Dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
    if calls:
        message["tool_calls"] = calls
    return message


class _ProcessorMixin:
    """The TracingProcessor methods; mixed into a subclass of the SDK's
    TracingProcessor when the SDK is imported."""

    def __init__(self) -> None:
        self._traces: Dict[str, _TraceState] = {}
        self._spans: Dict[str, _SpanState] = {}
        self._lock = threading.Lock()
        self.disabled = False

    # traces

    def on_trace_start(self, trace: Any) -> None:
        if self.disabled or not tracing_on():
            return
        try:
            name = get(trace, "name") or "Agent workflow"
            current = get_current_trace()
            if current is not None:
                wrapper = start_span("agent", str(name), attributes={"openai_agents.trace_id": get(trace, "trace_id")})
                state = _TraceState(wrapper.trace, wrapper)
            else:
                metadata = dict(get(trace, "metadata") or {})
                ours = Trace(
                    name=str(name),
                    id=get(trace, "trace_id"),
                    session_id=str(get(trace, "group_id")) if get(trace, "group_id") else None,
                    metadata=metadata or None,
                )
                state = _TraceState(ours, None)
            with self._lock:
                self._traces[str(get(trace, "trace_id"))] = state
        except Exception as exc:
            logger.debug("Caudals: on_trace_start failed: %s", exc)

    def on_trace_end(self, trace: Any) -> None:
        with self._lock:
            state = self._traces.pop(str(get(trace, "trace_id")), None)
        if state is None:
            return
        try:
            if state.wrapper is not None:
                if state.wrapper.input is None and state.first_input is not None:
                    state.wrapper.set_input(state.first_input)
                state.wrapper.end(output=state.last_output if state.wrapper.output is None else UNSET)
                return
            trace_obj = state.trace
            if trace_obj.input is None and state.first_input is not None:
                trace_obj.set_input(state.first_input)
            if trace_obj.output is None and state.last_output is not None:
                trace_obj.set_output(state.last_output)
            trace_obj.end()
        except Exception as exc:
            logger.debug("Caudals: on_trace_end failed: %s", exc)

    # spans

    def on_span_start(self, span: Any) -> None:
        if self.disabled:
            return
        try:
            trace_id = str(get(span, "trace_id"))
            with self._lock:
                state = self._traces.get(trace_id)
                parent_state = self._spans.get(str(get(span, "parent_id"))) if get(span, "parent_id") else None
            if state is None:
                return
            data = get(span, "span_data")
            data_type = get(data, "type") or "custom"
            kind = _KINDS.get(data_type, "function")
            parent: Any = parent_state.span if parent_state else (state.wrapper or state.trace)
            ours = start_span(kind, _span_name(data_type, data), parent=parent)
            if data_type == "agent":
                ours.set_agent(get(data, "name"))
            elif data_type == "handoff":
                ours.set_agent(get(data, "from_agent"), handoff_to=get(data, "to_agent"))
            elif data_type == "function":
                ours.set_tool(get(data, "name"))
            entry = _SpanState(ours, trace_id)
            entry.frame, entry.previous = set_current(ours.trace, ours)
            with self._lock:
                self._spans[str(get(span, "span_id"))] = entry
        except Exception as exc:
            logger.debug("Caudals: on_span_start failed: %s", exc)

    def on_function_tool_call_id(self, span: Any, call_id: str) -> None:
        with self._lock:
            entry = self._spans.get(str(get(span, "span_id")))
        if entry is not None and call_id:
            entry.span.set_tool(call_id=str(call_id))

    def on_span_end(self, span: Any) -> None:
        with self._lock:
            entry = self._spans.pop(str(get(span, "span_id")), None)
            state = self._traces.get(entry.trace_id) if entry else None
        if entry is None:
            return
        ours = entry.span
        if entry.frame is not None:
            previous = entry.previous
            if previous is not None and previous.span is not None and previous.span.ended:
                previous = None  # ended out of order: leave no stale span current
            restore_current(entry.frame, previous)
        try:
            self._fill(ours, get(span, "span_data"), state)
            error = get(span, "error")
            if error:
                ours.set_error({"type": "AgentsError", "message": get(error, "message") or str(error)})
                data = get(error, "data")
                if data:
                    ours.set_attribute("error_data", data)
        except Exception as exc:
            logger.debug("Caudals: could not read an Agents SDK span: %s", exc)
        ours.end()

    def _fill(self, ours: Span, data: Any, state: Optional[_TraceState]) -> None:
        kind = get(data, "type")
        if kind == "agent":
            attributes = {k: get(data, k) for k in ("tools", "handoffs", "output_type") if get(data, k)}
            ours.set_attributes(attributes)
        elif kind == "generation":
            ours.set_model(get(data, "model"), "openai", get(data, "model_config") or None)
            if get(data, "input") is not None:
                ours.set_input(get(data, "input"))
            output = get(data, "output")
            if output is not None:
                ours.set_output(output)
            ours.set_usage(**_usage(get(data, "usage")))
        elif kind == "response":
            response = get(data, "response")
            ours.set_model(get(response, "model"), "openai")
            if get(data, "input") is not None:
                ours.set_input(get(data, "input"))
            if response is not None:
                ours.set_output(response_message(response))
            ours.set_usage(**(_usage(get(data, "usage")) or _usage(get(response, "usage"))))
        elif kind == "function":
            ours.set_tool(get(data, "name"), arguments=_arguments(get(data, "input")), result=to_jsonable(get(data, "output")))
            if get(data, "mcp_data"):
                ours.set_attribute("mcp", get(data, "mcp_data"))
        elif kind == "handoff":
            ours.name = _span_name("handoff", data)  # to_agent is known only at the end
            ours.set_agent(get(data, "from_agent"), handoff_to=get(data, "to_agent"))
            parent = self._agent_span(ours)
            if parent is not None and get(data, "to_agent"):
                parent.set_agent(handoff_to=get(data, "to_agent"))
        elif kind == "guardrail":
            ours.set_attribute("triggered", bool(get(data, "triggered")))
            if get(data, "triggered"):
                ours.set_output({"triggered": True})
        elif kind == "custom":
            ours.set_attributes(get(data, "data") or {})
        elif kind == "mcp_tools":
            ours.set_attribute("server", get(data, "server"))
            ours.set_output(get(data, "result"))
        elif kind in ("transcription", "speech"):
            ours.set_model(get(data, "model"), "openai", get(data, "model_config") or None)
            if kind == "transcription":
                ours.set_output(get(data, "output"))
            else:
                ours.set_input(get(data, "input"))
        elif kind in ("task", "turn"):
            ours.set_attributes({k: get(data, k) for k in ("agent_name", "turn") if get(data, k) is not None})
        if state is not None and ours.kind == "llm":
            if state.first_input is None and ours.input is not None:
                state.first_input = ours.input
            if ours.output is not None:
                state.last_output = _answer(ours.output)

    def _agent_span(self, span: Span) -> Optional[Span]:
        with self._lock:
            spans = {s.span.id: s.span for s in self._spans.values()}
        current = spans.get(span.parent_id or "")
        while current is not None and current.kind != "agent":
            current = spans.get(current.parent_id or "")
        return current

    def shutdown(self) -> None:
        pass  # the Caudals SDK flushes on its own exit

    def force_flush(self) -> None:
        try:
            get_sdk().flush(5.0)
        except Exception:
            pass


def _answer(output: Any) -> Any:
    if isinstance(output, list) and len(output) == 1:
        output = output[0]  # generation spans hold a list of messages
    if isinstance(output, dict) and output.get("role") == "assistant" and isinstance(output.get("content"), str) and not output.get("tool_calls"):
        return output["content"]
    return output


def _span_name(data_type: str, data: Any) -> str:
    if data_type == "agent":
        return str(get(data, "name") or "agent")
    if data_type == "generation":
        return "generation %s" % get(data, "model") if get(data, "model") else "generation"
    if data_type == "response":
        return "response"
    if data_type == "function":
        return str(get(data, "name") or "function")
    if data_type == "handoff":
        return "handoff %s -> %s" % (get(data, "from_agent") or "?", get(data, "to_agent") or "?")
    if data_type == "guardrail":
        return str(get(data, "name") or "guardrail")
    if data_type == "custom":
        return str(get(data, "name") or "custom")
    if data_type == "mcp_tools":
        return "mcp list tools %s" % (get(data, "server") or "")
    if data_type == "turn":
        return "turn %s" % get(data, "turn")
    if data_type == "task":
        return str(get(data, "name") or "task")
    return data_type


_processor_class: Any = None
_processor: Any = None


def processor_class() -> type:
    global _processor_class
    from agents.tracing import TracingProcessor  # type: ignore[import-not-found]

    if _processor_class is None or TracingProcessor not in _processor_class.__mro__:
        _processor_class = type("CaudalsTracingProcessor", (_ProcessorMixin, TracingProcessor), {"__module__": __name__})
    return _processor_class


def __getattr__(name: str) -> Any:  # CaudalsTracingProcessor, built on first use
    if name == "CaudalsTracingProcessor":
        return processor_class()
    raise AttributeError(name)


def patch(module: ModuleType) -> None:
    global _processor
    if _processor is not None or not hasattr(module, "add_trace_processor"):
        return
    try:
        _processor = processor_class()()
        module.add_trace_processor(_processor)
    except Exception as exc:
        logger.debug("Caudals: could not add the Agents SDK processor: %s", exc)
        _processor = None


def unpatch() -> None:
    global _processor
    if _processor is None:
        return
    _processor.disabled = True
    try:
        import agents  # type: ignore[import-not-found]

        remove = getattr(agents, "remove_trace_processor", None)
        if remove is not None:
            remove(_processor)
    except Exception:
        pass
    _processor = None
