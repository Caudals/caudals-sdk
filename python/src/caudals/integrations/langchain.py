"""LangChain and LangGraph: a callback handler registered with LangChain's
configure hook, so every chain, graph, chat model, tool and retriever run is
traced without passing ``callbacks=``.

Runs map to spans: chains and graph nodes to ``chain`` (a LangGraph graph run
with no parent to ``agent``), chat models and LLMs to ``llm``, tools to
``tool`` (``transfer_to_<agent>`` tools to ``handoff``), retrievers to
``retrieval``. LangGraph's internal runs (channel writes, routing) are left
out and their children attach to the nearest kept run. A provider call made
inside a model run (OpenAI, Anthropic...) adds its model and usage to that
run's span instead of opening another one. LangGraph's ``thread_id`` becomes
the session.

Without auto-instrumentation, pass the handler yourself::

    from caudals.integrations.langchain import CaudalsCallbackHandler
    graph.invoke(state, config={"callbacks": [CaudalsCallbackHandler()]})
"""

from __future__ import annotations

import contextvars
import threading
from types import ModuleType
from typing import Any, Dict, List, Optional

from .._log import logger
from .._serialize import to_jsonable
from .._tracing import UNSET, Span, _Frame, get_current_span, restore_current, set_current, start_span
from ._patch import get, provider_from_class, tracing_on

GROUP = "langchain"
WATCH = ("langchain_core",)

_ROLES = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool", "function": "tool", "developer": "system"}
_HIDDEN_PREFIXES = ("ChannelWrite", "ChannelRead", "Branch<", "_write", "_route", "_control_branch")
_CONTROL_FLOW = ("GraphInterrupt", "ParentCommand", "GraphBubbleUp", "NodeInterrupt", "Interrupt")
_PARAMS = ("temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "max_output_tokens", "stop", "seed", "reasoning_effort", "frequency_penalty", "presence_penalty")


class _Run:
    __slots__ = ("span", "frame", "previous", "parent", "transparent")

    def __init__(self, span: Optional[Span], parent: Optional[Span], transparent: bool = False) -> None:
        self.span = span
        self.parent = parent  # for transparent runs: the span children attach to
        self.frame: Optional[_Frame] = None
        self.previous: Optional[_Frame] = None
        self.transparent = transparent


# Shared by every handler instance, so a run seen twice is traced once.
_runs: Dict[Any, _Run] = {}
_lock = threading.Lock()
_handler: Any = None
_hook_var: Optional[contextvars.ContextVar] = None
_handler_class: Any = None


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------


def message_dict(message: Any) -> Any:
    """A LangChain message as ``{role, content, ...}``."""
    if isinstance(message, dict):
        return to_jsonable(message)
    kind = getattr(message, "type", None)
    if kind is None or not hasattr(message, "content"):
        return to_jsonable(message)
    role = getattr(message, "role", None) if kind == "chat" else _ROLES.get(str(kind).replace("Chunk", "").lower(), str(kind))
    out: Dict[str, Any] = {"role": role or "user", "content": to_jsonable(message.content)}
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        out["tool_calls"] = [
            {"id": get(c, "id"), "name": get(c, "name"), "arguments": to_jsonable(get(c, "args"))} for c in tool_calls
        ]
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        out["tool_call_id"] = tool_call_id
    name = getattr(message, "name", None)
    if name and role in ("tool", "assistant"):
        out["name"] = name
    return out


def lc_jsonable(value: Any, depth: int = 0) -> Any:
    """Messages and documents in readable form, anything else JSON-safe."""
    if depth > 8:
        return to_jsonable(value)
    if isinstance(value, dict):
        return {str(k): lc_jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [lc_jsonable(v, depth + 1) for v in value]
    if hasattr(value, "type") and hasattr(value, "content") and not isinstance(value, (str, bytes)):
        return message_dict(value)
    if hasattr(value, "page_content"):
        return {"content": value.page_content, "metadata": to_jsonable(getattr(value, "metadata", None) or {})}
    return to_jsonable(value)


def _usage(response: Any) -> Dict[str, Any]:
    """Token usage from an LLMResult: the message's usage_metadata, else the
    provider's llm_output."""
    usage: Dict[str, Any] = {}
    generations = get(response, "generations") or []
    message = None
    if generations and generations[0]:
        message = get(generations[0][0], "message")
    metadata = get(message, "usage_metadata")
    if metadata:
        usage["input_tokens"] = get(metadata, "input_tokens")
        usage["output_tokens"] = get(metadata, "output_tokens")
        usage["cached_input_tokens"] = get(metadata, "input_token_details", "cache_read")
        usage["reasoning_tokens"] = get(metadata, "output_token_details", "reasoning")
    else:
        token_usage = get(response, "llm_output", "token_usage") or get(response, "llm_output", "usage") or {}
        usage["input_tokens"] = get(token_usage, "prompt_tokens") or get(token_usage, "input_tokens")
        usage["output_tokens"] = get(token_usage, "completion_tokens") or get(token_usage, "output_tokens")
    return {k: v for k, v in usage.items() if isinstance(v, (int, float))}


def _model(serialized: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    params = kwargs.get("invocation_params") or {}
    metadata = kwargs.get("metadata") or {}
    name = (
        params.get("model")
        or params.get("model_name")
        or params.get("model_id")
        or params.get("deployment_name")
        or metadata.get("ls_model_name")
    )
    provider = metadata.get("ls_provider")
    if not provider:
        ident = get(serialized, "id") or []
        provider = provider_from_class(ident[-1] if ident else params.get("_type"))
    parameters = {k: params[k] for k in _PARAMS if params.get(k) is not None}
    if metadata.get("ls_temperature") is not None and "temperature" not in parameters:
        parameters["temperature"] = metadata["ls_temperature"]
    model: Dict[str, Any] = {}
    if name:
        model["name"] = str(name)
    if provider:
        model["provider"] = str(provider)
    if parameters:
        model["parameters"] = parameters
    return model


def _name(serialized: Any, kwargs: Dict[str, Any], default: str) -> str:
    name = kwargs.get("name") or get(serialized, "name")
    if not name:
        ident = get(serialized, "id")
        if isinstance(ident, list) and ident:
            name = ident[-1]
    return str(name or default)


# ---------------------------------------------------------------------------
# Run bookkeeping
# ---------------------------------------------------------------------------


def _parent_of(parent_run_id: Any) -> Any:
    """The span a new run attaches to: its parent run's, else whatever is
    current (UNSET), so runs nest under ``caudals.trace``."""
    if parent_run_id is None:
        return UNSET
    with _lock:
        parent = _runs.get(parent_run_id)
    if parent is None:
        return UNSET
    if parent.transparent:
        return parent.parent if parent.parent is not None else UNSET
    return parent.span


def _start(
    run_id: Any,
    parent_run_id: Any,
    kind: str,
    name: str,
    *,
    input: Any = UNSET,
    model: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    activate: bool = True,
) -> Optional[Span]:
    if run_id is None or not tracing_on():
        return None
    with _lock:
        if run_id in _runs:  # another handler instance already traces it
            return None
    metadata = metadata or {}
    parent = _parent_of(parent_run_id)
    hidden = "langsmith:hidden" in (tags or []) or name.startswith(_HIDDEN_PREFIXES) or (
        name == "RunnableCallable" and "langgraph_node" in metadata
    )
    if hidden:
        resolved = parent if isinstance(parent, Span) else get_current_span()
        with _lock:
            _runs[run_id] = _Run(None, resolved, transparent=True)
        return None
    session_id = metadata.get("thread_id") or metadata.get("session_id") or metadata.get("conversation_id")
    try:
        span = start_span(
            kind,
            name,
            parent=parent,
            input=input,
            model=model,
            session_id=str(session_id) if session_id else None,
            user_id=str(metadata["user_id"]) if metadata.get("user_id") else None,
        )
    except Exception as exc:
        logger.debug("Caudals: could not start a LangChain span: %s", exc)
        return None
    if kind == "chain" and metadata.get("ls_integration") == "langgraph" and "langgraph_node" not in metadata:
        span.kind = "agent"  # a graph invoked directly, not one of its nodes
        span.set_agent(name)
    attributes = {k: metadata[k] for k in ("langgraph_node", "langgraph_step") if k in metadata}
    if attributes:
        span.set_attributes(attributes)
    run = _Run(span, None)
    if activate:
        run.frame, run.previous = set_current(span.trace, span)
    with _lock:
        _runs[run_id] = run
    return span


def _end(run_id: Any, *, output: Any = UNSET, error: Optional[BaseException] = None) -> Optional[Span]:
    with _lock:
        run = _runs.pop(run_id, None)
    if run is None or run.span is None:
        return None
    span = run.span
    if run.frame is not None:
        previous = run.previous
        while previous is not None and previous.span is not None and previous.span.ended:
            previous = _previous_frames.get(id(previous))
        restore_current(run.frame, previous)
        _previous_frames[id(run.frame)] = run.previous
    try:
        if error is not None and type(error).__name__ in _CONTROL_FLOW:
            error = None  # LangGraph's control flow (interrupts, Command) is not a failure
        span.end(output=output, error=error)
    except Exception as exc:
        logger.debug("Caudals: could not end a LangChain span: %s", exc)
    return span


# frames we created -> the frame that was current before, to skip ended ones
_previous_frames: Dict[int, Optional[_Frame]] = {}


def _forget_frames() -> None:
    if len(_previous_frames) > 10_000:
        _previous_frames.clear()


# ---------------------------------------------------------------------------
# The handler
# ---------------------------------------------------------------------------


class _HandlerMixin:
    """Callback methods; mixed into a subclass of LangChain's
    BaseCallbackHandler when LangChain is imported."""

    run_inline = True  # called in the run's own context, so spans nest
    raise_error = False
    ignore_retry = True
    ignore_custom_event = True

    # chains and graphs

    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: Any, parent_run_id: Any = None, tags: Any = None, metadata: Any = None, **kwargs: Any) -> None:
        try:
            _forget_frames()
            name = _name(serialized, kwargs, "chain")
            _start(run_id, parent_run_id, "chain", name, input=lc_jsonable(inputs), tags=tags, metadata=metadata)
        except Exception as exc:
            logger.debug("Caudals: on_chain_start failed: %s", exc)

    def on_chain_end(self, outputs: Any, *, run_id: Any, **kwargs: Any) -> None:
        try:
            _end(run_id, output=lc_jsonable(outputs))
        except Exception as exc:
            logger.debug("Caudals: on_chain_end failed: %s", exc)

    def on_chain_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        _end(run_id, error=error)

    # models

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: Any, parent_run_id: Any = None, tags: Any = None, metadata: Any = None, **kwargs: Any) -> None:
        try:
            kwargs["metadata"] = metadata
            model = _model(serialized, kwargs)
            batch = messages[0] if messages and len(messages) == 1 else messages
            converted = [message_dict(m) for m in batch] if batch and not isinstance(batch[0], list) else lc_jsonable(batch)
            name = "chat %s" % model["name"] if model.get("name") else _name(serialized, {}, "chat")
            _start(run_id, parent_run_id, "llm", name, input=converted, model=model, tags=tags, metadata=metadata)
        except Exception as exc:
            logger.debug("Caudals: on_chat_model_start failed: %s", exc)

    def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: Any, parent_run_id: Any = None, tags: Any = None, metadata: Any = None, **kwargs: Any) -> None:
        try:
            kwargs["metadata"] = metadata
            model = _model(serialized, kwargs)
            name = "llm %s" % model["name"] if model.get("name") else _name(serialized, {}, "llm")
            prompt_input = prompts[0] if prompts and len(prompts) == 1 else prompts
            _start(run_id, parent_run_id, "llm", name, input=prompt_input, model=model, tags=tags, metadata=metadata)
        except Exception as exc:
            logger.debug("Caudals: on_llm_start failed: %s", exc)

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        try:
            with _lock:
                run = _runs.get(run_id)
            span = run.span if run else None
            if span is None:
                _end(run_id)
                return
            generations = get(response, "generations") or []
            outputs = []
            for group in generations:
                for generation in group or []:
                    message = get(generation, "message")
                    outputs.append(message_dict(message) if message is not None else get(generation, "text"))
            usage = _usage(response)
            if usage:
                span.set_usage(**usage)
            model_name = get(response, "llm_output", "model_name") or get(response, "llm_output", "model")
            if not model_name and generations and generations[0]:
                meta = get(generations[0][0], "message", "response_metadata") or {}
                model_name = get(meta, "model_name") or get(meta, "model")
            if model_name and not (span.model or {}).get("name"):
                span.set_model(name=str(model_name))
            _end(run_id, output=outputs[0] if len(outputs) == 1 else outputs)
        except Exception as exc:
            logger.debug("Caudals: on_llm_end failed: %s", exc)
            _end(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        _end(run_id, error=error)

    # tools

    def on_tool_start(self, serialized: Any, input_str: Any, *, run_id: Any, parent_run_id: Any = None, tags: Any = None, metadata: Any = None, inputs: Any = None, **kwargs: Any) -> None:
        try:
            name = _name(serialized, kwargs, "tool")
            arguments = inputs if inputs is not None else input_str
            handoff = name.startswith(("transfer_to_", "handoff_to_"))
            span = _start(run_id, parent_run_id, "handoff" if handoff else "tool", name, tags=tags, metadata=metadata)
            if span is not None:
                span.set_tool(name, call_id=kwargs.get("tool_call_id"), arguments=lc_jsonable(arguments))
                if handoff:
                    target = name.split("_to_", 1)[1]
                    agent = _enclosing_agent(span)
                    span.set_agent(agent, handoff_to=target)
        except Exception as exc:
            logger.debug("Caudals: on_tool_start failed: %s", exc)

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        try:
            with _lock:
                run = _runs.get(run_id)
            if run is not None and run.span is not None:
                result = getattr(output, "content", output) if hasattr(output, "type") else output
                run.span.set_tool(arguments=UNSET, result=lc_jsonable(result))
            _end(run_id)
        except Exception as exc:
            logger.debug("Caudals: on_tool_end failed: %s", exc)

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        _end(run_id, error=error)

    # retrievers

    def on_retriever_start(self, serialized: Any, query: str, *, run_id: Any, parent_run_id: Any = None, tags: Any = None, metadata: Any = None, **kwargs: Any) -> None:
        try:
            span = _start(run_id, parent_run_id, "retrieval", _name(serialized, kwargs, "retriever"), tags=tags, metadata=metadata)
            if span is not None:
                span.set_retrieval(query=query)
        except Exception as exc:
            logger.debug("Caudals: on_retriever_start failed: %s", exc)

    def on_retriever_end(self, documents: Any, *, run_id: Any, **kwargs: Any) -> None:
        try:
            with _lock:
                run = _runs.get(run_id)
            if run is not None and run.span is not None:
                run.span.set_retrieval(documents=list(documents or []))
            _end(run_id)
        except Exception as exc:
            logger.debug("Caudals: on_retriever_end failed: %s", exc)

    def on_retriever_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        _end(run_id, error=error)


def _enclosing_agent(span: Span) -> Optional[str]:
    """The name of the agent span a handoff happens in, when it is known."""
    with _lock:
        trace_spans = [r.span for r in _runs.values() if r.span is not None and r.span.trace is span.trace]
    by_id = {s.id: s for s in trace_spans}
    current = by_id.get(span.parent_id or "")
    while current is not None:
        if current.kind == "agent" or (current.attributes or {}).get("langgraph_node"):
            return current.name
        current = by_id.get(current.parent_id or "")
    return None


def _make_handler_class(base: type) -> type:
    return type("CaudalsCallbackHandler", (_HandlerMixin, base), {"__module__": __name__})


def handler_class() -> type:
    """The handler class, built on LangChain's BaseCallbackHandler."""
    global _handler_class
    from langchain_core.callbacks import BaseCallbackHandler  # type: ignore[import-not-found]

    if _handler_class is None or BaseCallbackHandler not in _handler_class.__mro__:
        _handler_class = _make_handler_class(BaseCallbackHandler)
    return _handler_class


def __getattr__(name: str) -> Any:  # CaudalsCallbackHandler, built on first use
    if name == "CaudalsCallbackHandler":
        return handler_class()
    raise AttributeError(name)


def patch(module: ModuleType) -> None:
    """Register the handler for every LangChain run."""
    global _handler, _hook_var
    if _hook_var is not None:
        return
    try:
        from langchain_core.tracers.context import register_configure_hook  # type: ignore[import-not-found]
    except Exception as exc:
        logger.debug("Caudals: LangChain has no configure hook: %s", exc)
        return
    _handler = handler_class()()
    _hook_var = contextvars.ContextVar("caudals_langchain_handler", default=_handler)
    register_configure_hook(_hook_var, True)


def unpatch() -> None:
    global _handler, _hook_var
    if _hook_var is None:
        return
    try:
        from langchain_core.tracers import context  # type: ignore[import-not-found]

        hooks = getattr(context, "_configure_hooks", None)
        if isinstance(hooks, list):
            hooks[:] = [h for h in hooks if not (isinstance(h, tuple) and h and h[0] is _hook_var)]
    except Exception:
        pass
    _hook_var.set(None)
    _hook_var = None
    _handler = None
    with _lock:
        _runs.clear()
