"""Traces, spans and sessions, propagated with ``contextvars``.

The outermost ``trace`` opens a trace (one turn or request) without a root
span. A ``trace`` or ``span`` inside it opens a span. A span opened with no
trace around it, which is what every auto-instrumented call does, opens an
implicit trace that mirrors it. Spans and traces are sent once, when they end.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import inspect
import threading
import weakref
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ._ids import new_span_id, new_trace_id, normalize_trace_id
from ._live import Collector, is_live, output_of
from ._log import logger, warn_once
from ._sdk import SDK, get_sdk
from ._serialize import iso, now, to_jsonable

SPAN_KINDS = (
    "llm",
    "tool",
    "retrieval",
    "agent",
    "handoff",
    "guardrail",
    "embedding",
    "rerank",
    "chain",
    "function",
    "event",
)
_USAGE_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens", "cost_usd")


class _Unset:
    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


class _Frame:
    __slots__ = ("trace", "span")

    def __init__(self, trace: "Trace", span: Optional["Span"]) -> None:
        self.trace = trace
        self.span = span


_current: "contextvars.ContextVar[Optional[_Frame]]" = contextvars.ContextVar("caudals_current", default=None)
_session: "contextvars.ContextVar[Optional[session]]" = contextvars.ContextVar("caudals_session", default=None)


def _error_dict(error: Any, type_: Optional[str] = None, message: Optional[str] = None) -> Dict[str, str]:
    if isinstance(error, BaseException):
        return {"type": type_ or type(error).__name__, "message": message or str(error) or type(error).__name__}
    if isinstance(error, dict):
        return {"type": str(error.get("type") or type_ or "Error"), "message": str(error.get("message") or message or "")}
    return {"type": type_ or "Error", "message": message or str(error)}


# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------


class Trace:
    """One turn or request of an agent. Get the current one with
    :func:`get_current_trace`."""

    def __init__(
        self,
        *,
        sdk: Optional[SDK] = None,
        name: Optional[str] = None,
        agent: Optional[str] = None,
        environment: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        input: Any = UNSET,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Iterable[str]] = None,
        release: Optional[str] = None,
        id: Optional[str] = None,
        start_time: Optional[float] = None,
        sampled: Optional[bool] = None,
        implicit: bool = False,
    ) -> None:
        self._sdk = sdk or get_sdk()
        settings = self._sdk.settings
        active_session = _session.get()
        self.id = normalize_trace_id(id) if id else new_trace_id()
        self.name = name
        self.agent = agent or (active_session.agent if active_session else None) or settings.agent
        self.environment = environment or settings.environment
        self.session_id = session_id or (active_session.id if active_session else None)
        self.user_id = user_id or (active_session.user_id if active_session else None)
        self.release = release or settings.release
        self.metadata: Dict[str, Any] = dict(metadata) if metadata else {}
        self.tags: List[str] = list(tags) if tags else []
        self.started_at = start_time if start_time is not None else now()
        self.ended_at: Optional[float] = None
        self.status = "ok"
        self.error: Optional[Dict[str, str]] = None
        self.input: Any = None
        self.output: Any = None
        self.implicit = implicit
        if sampled is None:
            recording = self._sdk.sample()
        else:
            recording = bool(sampled) and self._sdk.active
        if recording and not self.agent:
            warn_once(
                "no-agent",
                "Caudals: no agent is set, so traces are not sent. Pass agent= to caudals.init() "
                "or set CAUDALS_AGENT.",
            )
            recording = False
        self.recording = recording
        self._usage: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._ended = False
        if input is not UNSET:
            self.set_input(input)

    # setters return self so calls can chain

    def set_input(self, value: Any) -> "Trace":
        if self.recording:
            self.input = to_jsonable(value)
        return self

    def set_output(self, value: Any) -> "Trace":
        if self.recording:
            self.output = to_jsonable(value)
        return self

    def set_error(self, error: Any, *, type: Optional[str] = None, message: Optional[str] = None) -> "Trace":
        self.status = "error"
        self.error = _error_dict(error, type, message)
        return self

    def update(
        self,
        *,
        name: Optional[str] = None,
        input: Any = UNSET,
        output: Any = UNSET,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Iterable[str]] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        release: Optional[str] = None,
        status: Optional[str] = None,
    ) -> "Trace":
        if name:
            self.name = name
        if input is not UNSET:
            self.set_input(input)
        if output is not UNSET:
            self.set_output(output)
        if metadata:
            self.metadata.update(metadata)
        if tags:
            self.tags.extend(t for t in tags if t not in self.tags)
        if user_id:
            self.user_id = user_id
        if session_id:
            self.session_id = session_id
        if release:
            self.release = release
        if status in ("ok", "error"):
            self.status = status
        return self

    @property
    def usage(self) -> Dict[str, float]:
        """Tokens and cost summed over the spans of this trace that ended."""
        with self._lock:
            return dict(self._usage)

    @property
    def ended(self) -> bool:
        return self._ended

    def _add_usage(self, usage: Optional[Dict[str, Any]]) -> None:
        if not usage:
            return
        with self._lock:
            for key in _USAGE_FIELDS:
                value = usage.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self._usage[key] = self._usage.get(key, 0) + value

    def end(self, *, output: Any = UNSET, error: Any = None, end_time: Optional[float] = None) -> None:
        with self._lock:
            if self._ended:
                return
            self._ended = True
        try:
            if output is not UNSET:
                self.set_output(output)
            if error is not None:
                self.set_error(error)
            self.ended_at = end_time if end_time is not None else now()
            if self.recording:
                self._sdk.emit(self.to_event())
        except Exception as exc:
            logger.warning("Caudals: could not end trace %s: %s", self.id, exc)

    def to_event(self) -> Dict[str, Any]:
        sdk = self._sdk
        event: Dict[str, Any] = {
            "type": "trace",
            "id": self.id,
            "agent": self.agent,
            "environment": self.environment,
            "started_at": iso(self.started_at),
        }
        _put(event, "ended_at", iso(self.ended_at))
        _put(event, "name", self.name)
        _put(event, "session_id", self.session_id)
        _put(event, "user_id", self.user_id)
        _put(event, "input", sdk.prepare(self.input))
        _put(event, "output", sdk.prepare(self.output))
        event["status"] = self.status
        _put(event, "error", self.error)
        _put(event, "release", self.release)
        _put(event, "agent_fingerprint", sdk.fingerprints.get(self.agent or ""))
        if self.metadata:
            _put(event, "metadata", sdk.prepare(self.metadata))
        if self.tags:
            event["tags"] = [str(t) for t in self.tags]
        return event

    def __repr__(self) -> str:
        return "<caudals.Trace %s %r>" % (self.id, self.name)


# ---------------------------------------------------------------------------
# Span
# ---------------------------------------------------------------------------


class Span:
    """A step inside a trace: an LLM call, a tool, a retrieval, an agent..."""

    def __init__(
        self,
        trace: Trace,
        *,
        kind: str,
        name: str,
        parent_id: Optional[str] = None,
        id: Optional[str] = None,
        start_time: Optional[float] = None,
    ) -> None:
        if kind not in SPAN_KINDS:
            logger.debug("Caudals: unknown span kind %r, using 'function'", kind)
            kind = "function"
        self.trace = trace
        self.kind = kind
        self.name = name or kind
        self.id = id or new_span_id()
        self.parent_id = parent_id
        self.started_at = start_time if start_time is not None else now()
        self.ended_at: Optional[float] = None
        self.status = "ok"
        self.error: Optional[Dict[str, str]] = None
        self.input: Any = None
        self.output: Any = None
        self.model: Optional[Dict[str, Any]] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.tool: Optional[Dict[str, Any]] = None
        self.retrieval: Optional[Dict[str, Any]] = None
        self.agent: Optional[Dict[str, Any]] = None
        self.attributes: Dict[str, Any] = {}
        self.implicit_root = False
        self._lock = threading.Lock()
        self._ended = False

    @property
    def trace_id(self) -> str:
        return self.trace.id

    @property
    def recording(self) -> bool:
        return self.trace.recording

    @property
    def ended(self) -> bool:
        return self._ended

    def set_input(self, value: Any) -> "Span":
        if self.recording:
            self.input = to_jsonable(value)
        return self

    def set_output(self, value: Any) -> "Span":
        if self.recording:
            self.output = to_jsonable(value)
        return self

    def set_attribute(self, key: str, value: Any) -> "Span":
        if self.recording:
            self.attributes[str(key)] = to_jsonable(value)
        return self

    def set_attributes(self, values: Optional[Dict[str, Any]]) -> "Span":
        for key, value in (values or {}).items():
            self.set_attribute(key, value)
        return self

    def set_model(
        self,
        name: Optional[str] = None,
        provider: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> "Span":
        model = dict(self.model or {})
        if provider:
            model["provider"] = str(provider)
        if name:
            model["name"] = str(name)
        if parameters:
            params = dict(model.get("parameters") or {})
            params.update({k: to_jsonable(v) for k, v in parameters.items() if v is not None})
            model["parameters"] = params
        self.model = model or None
        return self

    def set_usage(
        self,
        input_tokens: Optional[float] = None,
        output_tokens: Optional[float] = None,
        cached_input_tokens: Optional[float] = None,
        reasoning_tokens: Optional[float] = None,
        cost_usd: Optional[float] = None,
    ) -> "Span":
        usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_input_tokens": cached_input_tokens,
            "reasoning_tokens": reasoning_tokens,
            "cost_usd": cost_usd,
        }
        clean = {k: v for k, v in usage.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        self.usage = clean or None
        return self

    def set_tool(
        self,
        name: Optional[str] = None,
        *,
        call_id: Optional[str] = None,
        arguments: Any = UNSET,
        result: Any = UNSET,
    ) -> "Span":
        tool = dict(self.tool or {})
        if name:
            tool["name"] = str(name)
        if call_id:
            tool["call_id"] = str(call_id)
        if self.recording:
            if arguments is not UNSET:
                tool["arguments"] = to_jsonable(arguments)
            if result is not UNSET:
                tool["result"] = to_jsonable(result)
        self.tool = tool or None
        return self

    def set_retrieval(self, query: Any = UNSET, documents: Any = UNSET) -> "Span":
        retrieval = dict(self.retrieval or {})
        if self.recording:
            if query is not UNSET:
                retrieval["query"] = to_jsonable(query)
            if documents is not UNSET:
                retrieval["documents"] = [_document(d) for d in (documents or [])]
        self.retrieval = retrieval or None
        return self

    def set_agent(self, name: Optional[str] = None, handoff_to: Optional[str] = None) -> "Span":
        agent = dict(self.agent or {})
        if name:
            agent["name"] = str(name)
        if handoff_to:
            agent["handoff_to"] = str(handoff_to)
        self.agent = agent or None
        return self

    def set_handoff(self, to: str) -> "Span":
        """Record that this agent hands the conversation to agent ``to``."""
        return self.set_agent(handoff_to=to)

    def set_error(self, error: Any, *, type: Optional[str] = None, message: Optional[str] = None) -> "Span":
        self.status = "error"
        self.error = _error_dict(error, type, message)
        return self

    def update(self, **fields: Any) -> "Span":
        """Set several fields at once: input, output, attributes, model,
        usage, tool, retrieval, agent, name, status."""
        for key, value in fields.items():
            if key == "input":
                self.set_input(value)
            elif key == "output":
                self.set_output(value)
            elif key == "attributes":
                self.set_attributes(value)
            elif key == "model" and isinstance(value, dict):
                self.set_model(value.get("name"), value.get("provider"), value.get("parameters"))
            elif key == "usage" and isinstance(value, dict):
                self.set_usage(**{k: value.get(k) for k in _USAGE_FIELDS})
            elif key == "tool" and isinstance(value, dict):
                self.set_tool(
                    value.get("name"),
                    call_id=value.get("call_id"),
                    arguments=value.get("arguments", UNSET),
                    result=value.get("result", UNSET),
                )
            elif key == "retrieval" and isinstance(value, dict):
                self.set_retrieval(value.get("query", UNSET), value.get("documents", UNSET))
            elif key == "agent" and isinstance(value, dict):
                self.set_agent(value.get("name"), value.get("handoff_to"))
            elif key == "name" and value:
                self.name = str(value)
            elif key == "status" and value in ("ok", "error"):
                self.status = value
            elif key == "error" and value is not None:
                self.set_error(value)
            else:
                self.set_attribute(key, value)
        return self

    def enrich(self, *, model: Optional[Dict[str, Any]] = None, usage: Optional[Dict[str, Any]] = None) -> None:
        """Fill in model and usage when they are missing. Used when a provider
        call runs inside an LLM span opened by a framework integration."""
        if model:
            current = self.model or {}
            self.set_model(
                None if current.get("name") else model.get("name"),
                None if current.get("provider") else model.get("provider"),
                None if current.get("parameters") else model.get("parameters"),
            )
        if usage and not self.usage:
            self.set_usage(**{k: usage.get(k) for k in _USAGE_FIELDS})

    def end(self, *, output: Any = UNSET, error: Any = None, end_time: Optional[float] = None) -> None:
        with self._lock:
            if self._ended:
                return
            self._ended = True
        try:
            if output is not UNSET:
                self.set_output(output)
            if error is not None:
                self.set_error(error)
            self.ended_at = end_time if end_time is not None else now()
            self.trace._add_usage(self.usage)
            if self.recording:
                self.trace._sdk.emit(self.to_event())
            if self.implicit_root:
                trace = self.trace
                if trace.input is None:
                    trace.input = self.input
                if trace.output is None:
                    trace.output = self.output
                if self.status == "error" and trace.status != "error":
                    trace.status, trace.error = "error", self.error
                trace.end(end_time=self.ended_at)
        except Exception as exc:
            logger.warning("Caudals: could not end span %s: %s", self.id, exc)

    def to_event(self) -> Dict[str, Any]:
        sdk = self.trace._sdk
        event: Dict[str, Any] = {
            "type": "span",
            "id": self.id,
            "trace_id": self.trace.id,
            "kind": self.kind,
            "name": self.name,
            "started_at": iso(self.started_at),
        }
        _put(event, "parent_id", self.parent_id)
        _put(event, "ended_at", iso(self.ended_at))
        event["status"] = self.status
        _put(event, "error", self.error)
        _put(event, "input", sdk.prepare(self.input))
        _put(event, "output", sdk.prepare(self.output))
        _put(event, "model", self.model)
        _put(event, "usage", self.usage)
        if self.tool:
            tool = dict(self.tool)
            for key in ("arguments", "result"):
                if key in tool:
                    tool[key] = sdk.prepare(tool[key])
            event["tool"] = tool
        if self.retrieval:
            retrieval = dict(self.retrieval)
            if "query" in retrieval:
                retrieval["query"] = sdk.prepare(retrieval["query"])
            if "documents" in retrieval:
                docs = []
                for doc in retrieval["documents"]:
                    doc = dict(doc)
                    if "content" in doc:
                        doc["content"] = sdk.prepare(doc["content"])
                    if "metadata" in doc:
                        doc["metadata"] = sdk.prepare(doc["metadata"])
                    docs.append(doc)
                retrieval["documents"] = docs
            event["retrieval"] = retrieval
        _put(event, "agent", self.agent)
        if self.attributes:
            event["attributes"] = sdk.prepare(self.attributes)
        return event

    def __repr__(self) -> str:
        return "<caudals.Span %s %s %r>" % (self.id, self.kind, self.name)


def _put(event: Dict[str, Any], key: str, value: Any) -> None:
    if value is not None and value != {} and value != []:
        event[key] = value


def _document(doc: Any) -> Dict[str, Any]:
    """Normalize a retrieved document to ``{id, content, score, source, metadata}``."""
    if isinstance(doc, str):
        return {"content": doc}
    if isinstance(doc, dict):
        out = {k: doc[k] for k in ("id", "content", "score", "source", "metadata") if doc.get(k) is not None}
        if "content" not in out:
            for key in ("page_content", "text", "document", "chunk"):
                if doc.get(key) is not None:
                    out["content"] = doc[key]
                    break
        return to_jsonable(out)
    out: Dict[str, Any] = {}
    content = getattr(doc, "page_content", None) or getattr(doc, "content", None) or getattr(doc, "text", None)
    if content is not None:
        out["content"] = content
    for key in ("id", "score", "source", "metadata"):
        value = getattr(doc, key, None)
        if value is not None:
            out[key] = value
    if not out:
        out["content"] = repr(doc)
    return to_jsonable(out)


# ---------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------


def get_current_trace() -> Optional[Trace]:
    frame = _current.get()
    return frame.trace if frame else None


def get_current_span() -> Optional[Span]:
    frame = _current.get()
    return frame.span if frame else None


def get_current_trace_id() -> Optional[str]:
    frame = _current.get()
    return frame.trace.id if frame else None


def get_current_span_id() -> Optional[str]:
    frame = _current.get()
    return frame.span.id if frame and frame.span else None


def current_llm_span() -> Optional[Span]:
    """The current span when it is an open ``llm`` span."""
    frame = _current.get()
    span = frame.span if frame else None
    if span is not None and span.kind == "llm" and not span.ended:
        return span
    return None


def activate(trace: Trace, span: Optional[Span] = None) -> "contextvars.Token":
    return _current.set(_Frame(trace, span))


def deactivate(token: "contextvars.Token") -> None:
    try:
        _current.reset(token)
    except ValueError:  # reset from another context: leave it
        pass


def set_current(trace: Trace, span: Optional[Span]) -> Tuple[_Frame, Optional[_Frame]]:
    """Make ``span`` current without a token, for callback-style integrations
    whose start and end hooks may not share a context."""
    previous = _current.get()
    frame = _Frame(trace, span)
    _current.set(frame)
    return frame, previous


def restore_current(frame: _Frame, previous: Optional[_Frame]) -> None:
    if _current.get() is frame:
        _current.set(previous)


def start_span(
    kind: str,
    name: str,
    *,
    parent: Any = UNSET,
    input: Any = UNSET,
    model: Optional[Dict[str, Any]] = None,
    attributes: Optional[Dict[str, Any]] = None,
    tool: Optional[Dict[str, Any]] = None,
    agent: Optional[Dict[str, Any]] = None,
    start_time: Optional[float] = None,
    id: Optional[str] = None,
    trace_id: Optional[str] = None,
    trace_name: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Span:
    """Start a span without making it current. ``parent`` is a Span, a Trace,
    or None for a new trace; by default it is whatever is current. With no
    trace, the span opens an implicit trace and becomes its root."""
    trace: Optional[Trace] = None
    parent_span: Optional[Span] = None
    if parent is UNSET:
        frame = _current.get()
        if frame is not None:
            trace, parent_span = frame.trace, frame.span
    elif isinstance(parent, Span):
        trace, parent_span = parent.trace, parent
    elif isinstance(parent, Trace):
        trace = parent
    implicit = trace is None
    if trace is None:
        trace = Trace(
            name=trace_name or name,
            id=trace_id,
            start_time=start_time,
            session_id=session_id,
            user_id=user_id,
            metadata=metadata,
            implicit=True,
        )
    span = Span(
        trace,
        kind=kind,
        name=name,
        parent_id=parent_span.id if parent_span is not None else None,
        id=id,
        start_time=start_time,
    )
    span.implicit_root = implicit
    if input is not UNSET:
        span.set_input(input)
    if model:
        span.set_model(model.get("name"), model.get("provider"), model.get("parameters"))
    if attributes:
        span.set_attributes(attributes)
    if tool:
        span.set_tool(tool.get("name"), call_id=tool.get("call_id"), arguments=tool.get("arguments", UNSET))
    if agent:
        span.set_agent(agent.get("name"), agent.get("handoff_to"))
    return span


# ---------------------------------------------------------------------------
# trace() and span(): decorators and context managers
# ---------------------------------------------------------------------------


def _signature(fn: Callable) -> Optional[inspect.Signature]:
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None


def _capture_args(sig: Optional[inspect.Signature], args: tuple, kwargs: dict) -> Any:
    if sig is None:
        return {"args": list(args), "kwargs": dict(kwargs)}
    try:
        bound = sig.bind_partial(*args, **kwargs)
    except TypeError:
        return {"args": list(args), "kwargs": dict(kwargs)}
    data: Dict[str, Any] = {}
    for name, value in bound.arguments.items():
        if name in ("self", "cls"):
            continue
        param = sig.parameters.get(name)
        if param is not None and param.kind is inspect.Parameter.VAR_POSITIONAL:
            if value:
                data[name] = list(value)
        elif param is not None and param.kind is inspect.Parameter.VAR_KEYWORD:
            data.update(value)
        else:
            data[name] = value
    return data


class _Scope:
    def __init__(
        self,
        mode: str,
        name: Optional[str] = None,
        kind: Optional[str] = None,
        *,
        input: Any = UNSET,
        agent: Optional[str] = None,
        environment: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Iterable[str]] = None,
        attributes: Optional[Dict[str, Any]] = None,
        model: Optional[Dict[str, Any]] = None,
        capture_input: bool = True,
        capture_output: bool = True,
        trace_id: Optional[str] = None,
    ) -> None:
        self.mode = mode
        self.name = name
        self.kind = kind
        self.input = input
        self.agent = agent
        self.environment = environment
        self.session_id = session_id
        self.user_id = user_id
        self.metadata = metadata
        self.tags = tags
        self.attributes = attributes
        self.model = model
        self.capture_input = capture_input
        self.capture_output = capture_output
        self.trace_id = trace_id
        self._entered: List[Tuple[Any, Any]] = []
        self._entered_lock = threading.Lock()

    # -- open and close ---------------------------------------------------

    def _open(self, name: str, input: Any) -> Tuple[Any, Any]:
        if not self.capture_input:
            input = UNSET
        frame = _current.get()
        if self.mode == "trace" and frame is None:
            trace = Trace(
                name=name,
                agent=self.agent,
                environment=self.environment,
                session_id=self.session_id,
                user_id=self.user_id,
                metadata=self.metadata,
                tags=self.tags,
                id=self.trace_id,
                input=input,
            )
            return trace, activate(trace, None)
        span = start_span(
            self.kind or "function",
            name,
            input=input,
            model=self.model,
            attributes=self.attributes,
            trace_id=self.trace_id,
            session_id=self.session_id,
            user_id=self.user_id,
            metadata=self.metadata,
        )
        if self.mode == "trace" and frame is not None and (self.metadata or self.tags):
            span.set_attributes(dict(self.metadata or {}, **({"tags": list(self.tags)} if self.tags else {})))
        return span, activate(span.trace, span)

    def _close(self, obj: Any, token: Any, output: Any = UNSET, error: Optional[BaseException] = None) -> None:
        if token is not None:
            deactivate(token)
        if obj is None:
            return
        try:
            if error is not None:
                obj.set_error(error)
            obj.end(output=output if self.capture_output else UNSET)
        except Exception as exc:
            logger.warning("Caudals: could not close %r: %s", obj, exc)

    def _safe_open(self, name: str, input: Any) -> Tuple[Any, Any]:
        try:
            return self._open(name, input)
        except Exception as exc:
            logger.warning("Caudals: could not open %s %r: %s", self.mode, name, exc)
            return None, None

    # -- context manager --------------------------------------------------

    def __enter__(self) -> Any:
        obj, token = self._safe_open(self.name or self.kind or self.mode, self.input)
        with self._entered_lock:
            self._entered.append((obj, token))
        return obj if obj is not None else _NOOP

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with self._entered_lock:
            obj, token = self._entered.pop() if self._entered else (None, None)
        self._close(obj, token, error=exc if isinstance(exc, BaseException) and not isinstance(exc, GeneratorExit) else None)

    async def __aenter__(self) -> Any:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.__exit__(exc_type, exc, tb)

    # -- decorator --------------------------------------------------------

    def __call__(self, fn: Callable) -> Callable:
        if not callable(fn):
            raise TypeError("caudals.%s() decorates a function" % self.mode)
        name = self.name or getattr(fn, "__name__", None) or self.mode
        sig = _signature(fn)
        scope = self

        def capture(args: tuple, kwargs: dict) -> Any:
            if scope.input is not UNSET:
                return scope.input
            if not scope.capture_input:
                return UNSET
            return _capture_args(sig, args, kwargs)

        def opened(args: tuple, kwargs: dict) -> Tuple[Any, Collector]:
            obj, token = scope._safe_open(name, capture(args, kwargs))
            if token is not None:
                deactivate(token)
            return obj, Collector()

        if inspect.isasyncgenfunction(fn):
            return functools.wraps(fn)(scope._follow_async(fn, opened))
        if inspect.isgeneratorfunction(fn):
            return functools.wraps(fn)(scope._follow(fn, opened))

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                obj, token = scope._safe_open(name, capture(args, kwargs))
                try:
                    result = await fn(*args, **kwargs)
                except BaseException as exc:
                    scope._close(obj, token, error=exc)
                    raise
                return scope._finish(obj, token, result)

            return async_wrapper

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            obj, token = scope._safe_open(name, capture(args, kwargs))
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                scope._close(obj, token, error=exc)
                raise
            return scope._finish(obj, token, result)

        return sync_wrapper

    # -- what a function returns before its work is done ---------------------

    def _finish(self, obj: Any, token: Any, result: Any) -> Any:
        """Closes with the result. A generator, a coroutine or a future has not
        run yet: it is followed until its end. The stream of a library cannot be
        followed without touching it, so it leaves no output."""
        try:
            if obj is None or not is_live(result):
                self._close(obj, token, output=result)
                return result
            follow = self._following(obj, result)
        except Exception as exc:
            logger.debug("Caudals: could not follow what %r returned: %s", obj, exc)
            follow = None
        if follow is None:
            output = output_of(result)
            self._close(obj, token, output=UNSET if output is None else output)
            return result
        if token is not None:
            deactivate(token)
        return follow

    def _following(self, obj: Any, result: Any) -> Any:
        """Something of the same type to give back, or None."""
        if isinstance(result, (asyncio.Future, concurrent.futures.Future)):
            result.add_done_callback(functools.partial(self._settle, obj))
            return result
        seen = Collector()
        if inspect.isgenerator(result):
            follow = self._follow(lambda: result, lambda args, kwargs: (obj, seen))()
        elif inspect.isasyncgen(result):
            follow = self._follow_async(lambda: result, lambda args, kwargs: (obj, seen))()
        elif inspect.iscoroutine(result):
            follow = self._await(obj, result)
        else:
            return None
        follow.__name__, follow.__qualname__ = result.__name__, result.__qualname__
        # Nobody may ever read it.
        weakref.finalize(follow, lambda: self._close(obj, None, output=seen.output() or UNSET))
        return follow

    def _settle(self, obj: Any, future: Any) -> None:
        try:
            if future.cancelled():
                error: Optional[BaseException] = asyncio.CancelledError()
            else:
                # exception() would count as reading the error, and asyncio would no longer say that nobody did.
                error = getattr(future, "_exception", None)
            self._close(obj, None, output=UNSET if error else future.result(), error=error)
        except Exception as exc:
            logger.debug("Caudals: could not read %r: %s", future, exc)
            self._close(obj, None)

    async def _await(self, obj: Any, coroutine: Any) -> Any:
        token = _resume(obj)
        try:
            result = await coroutine
        except BaseException as exc:
            self._close(obj, token, error=exc)
            raise
        return self._finish(obj, token, result)

    def _follow_async(self, fn: Callable, opened: Callable[[tuple, dict], Tuple[Any, Collector]]) -> Callable:
        scope = self

        async def agen_wrapper(*args: Any, **kwargs: Any) -> Any:
            agen = fn(*args, **kwargs)
            obj, seen = opened(args, kwargs)
            method, value = agen.asend, None
            while True:
                token = _resume(obj)
                try:
                    item = await method(value)
                except StopAsyncIteration:
                    if token is not None:
                        deactivate(token)
                    scope._close(obj, None, output=seen.output())
                    return
                except BaseException as exc:
                    if token is not None:
                        deactivate(token)
                    scope._close(obj, None, error=exc)
                    raise
                if token is not None:
                    deactivate(token)
                seen.add(item)
                try:
                    value = yield item
                    method = agen.asend
                except GeneratorExit:
                    try:
                        await agen.aclose()
                    finally:
                        scope._close(obj, None, output=seen.output())
                    raise
                except BaseException as exc:  # thrown in: forward it
                    method, value = agen.athrow, exc

        return agen_wrapper

    def _follow(self, fn: Callable, opened: Callable[[tuple, dict], Tuple[Any, Collector]]) -> Callable:
        scope = self

        def gen_wrapper(*args: Any, **kwargs: Any) -> Any:
            gen = fn(*args, **kwargs)
            obj, seen = opened(args, kwargs)
            method, value = gen.send, None
            while True:
                token = _resume(obj)
                try:
                    item = method(value)
                except StopIteration as stop:
                    if token is not None:
                        deactivate(token)
                    scope._close(obj, None, output=seen.output())
                    return stop.value
                except BaseException as exc:
                    if token is not None:
                        deactivate(token)
                    scope._close(obj, None, error=exc)
                    raise
                if token is not None:
                    deactivate(token)
                seen.add(item)
                try:
                    value = yield item
                    method = gen.send
                except GeneratorExit:
                    try:
                        gen.close()
                    finally:
                        scope._close(obj, None, output=seen.output())
                    raise
                except BaseException as exc:
                    method, value = gen.throw, exc

        return gen_wrapper


def _resume(obj: Any) -> Any:
    """Makes an open trace or span current again."""
    if obj is None:
        return None
    return activate(obj.trace, obj) if isinstance(obj, Span) else activate(obj, None)


class _NoopHandle:
    """Returned by a context manager when the SDK could not open a span, so
    user code that calls setters keeps working."""

    id = None
    trace_id = None

    def __getattr__(self, name: str) -> Any:
        def _noop(*args: Any, **kwargs: Any) -> "_NoopHandle":
            return self

        return _noop


_NOOP = _NoopHandle()


def trace(
    func: Any = None,
    *,
    name: Optional[str] = None,
    kind: Optional[str] = None,
    input: Any = UNSET,
    agent: Optional[str] = None,
    environment: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    tags: Optional[Iterable[str]] = None,
    capture_input: bool = True,
    capture_output: bool = True,
    trace_id: Optional[str] = None,
) -> Any:
    """Trace a function, or a block with ``with``.

    The outermost ``trace`` opens a trace (one turn or request of the agent);
    inside a trace it opens a span of ``kind`` (default ``function``). Works on
    sync and async functions and generators::

        @caudals.trace
        def answer(question): ...

        @caudals.trace(name="triage", kind="agent")
        async def triage(messages): ...

        with caudals.trace("answer", input=question) as t:
            t.set_output(reply)
    """
    if isinstance(func, str):
        name, func = func, None
    scope = _Scope(
        "trace",
        name,
        kind,
        input=input,
        agent=agent,
        environment=environment,
        session_id=session_id,
        user_id=user_id,
        metadata=metadata,
        tags=tags,
        capture_input=capture_input,
        capture_output=capture_output,
        trace_id=trace_id,
    )
    if func is not None:
        return scope(func)
    return scope


def span(
    kind: str = "function",
    name: Optional[str] = None,
    *,
    input: Any = UNSET,
    model: Optional[Dict[str, Any]] = None,
    attributes: Optional[Dict[str, Any]] = None,
    capture_input: bool = True,
    capture_output: bool = True,
) -> Any:
    """A span of ``kind`` for a custom step, as a context manager or decorator::

        with caudals.span(kind="retrieval", name="search_knowledge") as s:
            docs = search(query)
            s.set_retrieval(query=query, documents=docs)

    Kinds: llm, tool, retrieval, agent, handoff, guardrail, embedding, rerank,
    chain, function, event."""
    return _Scope(
        "span",
        name or kind,
        kind,
        input=input,
        model=model,
        attributes=attributes,
        capture_input=capture_input,
        capture_output=capture_output,
    )


class session:
    """Group the traces inside it into one conversation::

        with caudals.session("conv-2041", user_id="patient-88"):
            answer("Can I book a consultation?")
    """

    def __init__(
        self,
        id: str,
        user_id: Optional[str] = None,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Iterable[str]] = None,
        agent: Optional[str] = None,
    ) -> None:
        text = str(id)
        if len(text) > 128:
            logger.warning("Caudals: session ids hold at most 128 characters; cutting %r", text[:20] + "…")
            text = text[:128]
        self.id = text
        self.user_id = str(user_id) if user_id is not None else None
        self.metadata = metadata
        self.tags = list(tags) if tags else None
        self.agent = agent
        self._tokens: List[Any] = []

    def __enter__(self) -> "session":
        self._tokens.append(_session.set(self))
        self._emit_once()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._tokens:
            token = self._tokens.pop()
            try:
                _session.reset(token)
            except ValueError:
                pass

    async def __aenter__(self) -> "session":
        return self.__enter__()

    async def __aexit__(self, *exc: Any) -> None:
        self.__exit__(*exc)

    def _emit_once(self) -> None:
        try:
            sdk = get_sdk()
            agent = self.agent or sdk.settings.agent
            if not sdk.active or not agent:
                return
            if not sdk.sent_sessions.add(agent + "\x00" + self.id):
                return
            event: Dict[str, Any] = {
                "type": "session",
                "id": self.id,
                "agent": agent,
                "environment": sdk.settings.environment,
                "started_at": iso(now()),
            }
            _put(event, "user_id", self.user_id)
            if self.metadata:
                _put(event, "metadata", sdk.prepare(self.metadata))
            if self.tags:
                event["tags"] = [str(t) for t in self.tags]
            sdk.emit(event)
        except Exception as exc:
            logger.warning("Caudals: could not record session %s: %s", self.id, exc)


def get_current_session() -> Optional[session]:
    return _session.get()


def update_current_trace(**fields: Any) -> None:
    """Update the current trace (name, input, output, metadata, tags, user_id,
    session_id, release). Does nothing outside a trace."""
    trace_ = get_current_trace()
    if trace_ is not None:
        try:
            trace_.update(**fields)
        except Exception as exc:
            logger.warning("Caudals: could not update the trace: %s", exc)


def update_current_span(**fields: Any) -> None:
    """Update the current span. Does nothing outside a span."""
    span_ = get_current_span()
    if span_ is not None:
        try:
            span_.update(**fields)
        except Exception as exc:
            logger.warning("Caudals: could not update the span: %s", exc)
