"""Haystack 2.x: a tracer set with ``haystack.tracing.enable_tracing`` unless
another tracer is already active. Pipeline runs become ``chain`` spans,
agents ``agent``, and components a span by type: generators ``llm``,
retrievers ``retrieval``, embedders ``embedding``, rankers ``rerank``, tool
invokers ``tool``, anything else ``function``. Content (inputs and outputs)
is recorded whatever ``HAYSTACK_CONTENT_TRACING_ENABLED`` says; use ``mask``
to redact it."""

from __future__ import annotations

import contextlib
import contextvars
from types import ModuleType
from typing import Any, Dict, Iterator, List, Optional

from .._log import logger
from .._serialize import to_jsonable
from .._tracing import UNSET, Span, activate, deactivate, start_span
from ._patch import get, provider_from_class, tracing_on

GROUP = "haystack"
WATCH = ("haystack",)

_current_wrapper: "contextvars.ContextVar[Any]" = contextvars.ContextVar("caudals_haystack_span", default=None)
_KEEP_TAGS = ("haystack.component.visits", "haystack.agent.max_steps", "haystack.agent.steps_taken", "haystack.pipeline.max_runs_per_component")


def component_kind(component_type: str) -> str:
    text = component_type or ""
    if "Generator" in text:
        return "llm"
    if "Retriever" in text:
        return "retrieval"
    if "Embedder" in text:
        return "embedding"
    if "Ranker" in text:
        return "rerank"
    if "ToolInvoker" in text:
        return "tool"
    if text.endswith("Agent") or text == "Agent":
        return "agent"
    return "function"


def hs_jsonable(value: Any, depth: int = 0) -> Any:
    """Haystack messages and documents in readable form."""
    if depth > 8:
        return to_jsonable(value)
    if isinstance(value, dict):
        return {str(k): hs_jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [hs_jsonable(v, depth + 1) for v in value]
    if hasattr(value, "role") and hasattr(value, "text") and not isinstance(value, (str, bytes)):
        role = getattr(value.role, "value", value.role)
        out: Dict[str, Any] = {"role": str(role), "content": value.text}
        calls = getattr(value, "tool_calls", None)
        if calls:
            out["tool_calls"] = [{"id": get(c, "id"), "name": get(c, "tool_name"), "arguments": to_jsonable(get(c, "arguments"))} for c in calls]
        results = getattr(value, "tool_call_results", None)
        if results:
            out["content"] = [to_jsonable(get(r, "result")) for r in results]
            out["role"] = "tool"
        return out
    if hasattr(value, "content") and hasattr(value, "meta") and hasattr(value, "id"):
        doc: Dict[str, Any] = {"id": value.id, "content": value.content}
        if getattr(value, "score", None) is not None:
            doc["score"] = value.score
        if value.meta:
            doc["metadata"] = to_jsonable(value.meta)
        return doc
    return to_jsonable(value)


class CaudalsHaystackSpan:
    """Haystack's span interface over a Caudals span."""

    def __init__(self, span: Span) -> None:
        self.span = span

    def set_tag(self, key: str, value: Any) -> None:
        try:
            self._set(key, value)
        except Exception as exc:
            logger.debug("Caudals: could not read Haystack tag %s: %s", key, exc)

    def set_tags(self, tags: Dict[str, Any]) -> None:
        for key, value in (tags or {}).items():
            self.set_tag(key, value)

    def set_content_tag(self, key: str, value: Any) -> None:
        self.set_tag(key, value)  # always recorded: Caudals masks before sending

    def raw_span(self) -> Any:
        return self.span

    def get_correlation_data_for_logs(self) -> Dict[str, Any]:
        return {"trace_id": self.span.trace_id, "span_id": self.span.id}

    def _set(self, key: str, value: Any) -> None:
        span = self.span
        if key == "haystack.component.name":
            span.name = str(value)
        elif key in ("haystack.component.input", "haystack.pipeline.input_data", "haystack.agent.input"):
            data = hs_jsonable(value)
            if span.kind == "retrieval" and isinstance(data, dict) and "query" in data:
                span.set_retrieval(query=data["query"])
            elif span.kind == "llm" and isinstance(data, dict) and ("messages" in data or "prompt" in data):
                span.set_input(data.get("messages") or data.get("prompt"))
            else:
                span.set_input(data)
        elif key in ("haystack.component.output", "haystack.pipeline.output_data", "haystack.agent.output"):
            self._output(value)
        elif key in _KEEP_TAGS:
            span.set_attribute(key.split(".", 1)[1], value)

    def _output(self, value: Any) -> None:
        span = self.span
        if span.kind == "retrieval" and isinstance(value, dict) and "documents" in value:
            span.set_retrieval(documents=[hs_jsonable(d) for d in value["documents"] or []])
            return
        if span.kind == "llm" and isinstance(value, dict) and value.get("replies"):
            replies = value["replies"]
            first = replies[0]
            meta = getattr(first, "meta", None) or (value.get("meta") or [{}])[0] or {}
            span.set_output(hs_jsonable(first) if len(replies) == 1 else hs_jsonable(replies))
            usage = meta.get("usage") if isinstance(meta, dict) else None
            if isinstance(usage, dict):
                span.set_usage(
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    cached_input_tokens=get(usage, "prompt_tokens_details", "cached_tokens"),
                    reasoning_tokens=get(usage, "completion_tokens_details", "reasoning_tokens"),
                )
            if isinstance(meta, dict) and meta.get("model"):
                span.set_model(name=str(meta["model"]))
            return
        if span.kind == "embedding" and isinstance(value, dict):
            embedding = value.get("embedding")
            documents = value.get("documents")
            span.set_output({"count": len(documents) if documents is not None else 1 if embedding is not None else None})
            return
        span.set_output(hs_jsonable(value))


def _tracer_class() -> type:
    from haystack.tracing import Tracer  # type: ignore[import-not-found]

    class CaudalsHaystackTracer(Tracer):
        """Send Haystack pipeline and component spans to Caudals."""

        @contextlib.contextmanager
        def trace(self, operation_name: str, tags: Optional[Dict[str, Any]] = None, parent_span: Any = None) -> Iterator[Any]:
            if not tracing_on():
                yield _NoopSpan()
                return
            tags = dict(tags or {})
            component_type = str(tags.get("haystack.component.type") or "")
            if operation_name == "haystack.pipeline.run":
                kind, name = "chain", "pipeline"
            elif operation_name == "haystack.agent.run":
                kind, name = "agent", "agent"
            elif operation_name.startswith("haystack.agent.step"):
                kind, name = "chain", operation_name.rsplit(".", 1)[-1]
            else:
                kind, name = component_kind(component_type), str(tags.get("haystack.component.name") or component_type or operation_name)
            parent: Any = UNSET
            if isinstance(parent_span, CaudalsHaystackSpan):
                parent = parent_span.span
            model = None
            if kind == "llm":
                model = {"provider": provider_from_class(component_type) or "haystack"}
            span = start_span(kind, name, parent=parent, model=model)
            if kind == "agent":
                span.set_agent(name)
            wrapper = CaudalsHaystackSpan(span)
            wrapper.set_tags(tags)
            token = activate(span.trace, span)
            wrapper_token = _current_wrapper.set(wrapper)
            error: Optional[BaseException] = None
            try:
                yield wrapper
            except BaseException as exc:
                error = exc
                raise
            finally:
                try:
                    _current_wrapper.reset(wrapper_token)
                except ValueError:
                    pass
                deactivate(token)
                span.end(error=error)

        def current_span(self) -> Any:
            return _current_wrapper.get()

    return CaudalsHaystackTracer


class _NoopSpan:
    def set_tag(self, key: str, value: Any) -> None:
        pass

    def set_tags(self, tags: Dict[str, Any]) -> None:
        pass

    def set_content_tag(self, key: str, value: Any) -> None:
        pass

    def raw_span(self) -> Any:
        return None

    def get_correlation_data_for_logs(self) -> Dict[str, Any]:
        return {}


_tracer: Any = None


def __getattr__(name: str) -> Any:  # CaudalsHaystackTracer, built on first use
    if name == "CaudalsHaystackTracer":
        return _tracer_class()
    raise AttributeError(name)


def patch(module: ModuleType) -> None:
    global _tracer
    if _tracer is not None:
        return
    try:
        from haystack import tracing  # type: ignore[import-not-found]
    except Exception:
        return  # not Haystack 2.x
    try:
        if tracing.is_tracing_enabled():
            logger.warning(
                "Caudals: Haystack already has a tracer; Caudals leaves it in place. "
                "Use caudals.integrations.haystack.CaudalsHaystackTracer() instead, or send its OpenTelemetry spans to Caudals."
            )
            return
        _tracer = _tracer_class()()
        tracing.enable_tracing(_tracer)
    except Exception as exc:
        logger.debug("Caudals: could not enable the Haystack tracer: %s", exc)
        _tracer = None


def unpatch() -> None:
    global _tracer
    if _tracer is None:
        return
    try:
        from haystack import tracing  # type: ignore[import-not-found]

        if tracing.tracer.actual_tracer is _tracer:
            tracing.disable_tracing()
    except Exception:
        pass
    _tracer = None


__all__: List[str] = ["CaudalsHaystackSpan", "component_kind", "hs_jsonable", "patch", "unpatch"]
