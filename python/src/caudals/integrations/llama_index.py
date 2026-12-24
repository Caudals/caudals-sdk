"""LlamaIndex (``llama-index-core`` 0.10.20 and later): a span handler on the
root instrumentation dispatcher. Query and chat engines, synthesizers and
workflows map to ``chain`` (agents to ``agent``), retrievers to
``retrieval``, LLM chat and completion calls to ``llm``, embeddings to
``embedding``, tools to ``tool`` and node postprocessors to ``rerank``. Every
other LlamaIndex span is left out and its children attach to the nearest kept
one."""

from __future__ import annotations

import threading
from types import ModuleType
from typing import Any, Dict, List, Optional

from .._log import logger
from .._serialize import to_jsonable
from .._tracing import UNSET, Span, _Frame, restore_current, set_current, start_span
from ._patch import get, provider_from_class, tracing_on

GROUP = "llama_index"
WATCH = ("llama_index.core",)

_LLM_METHODS = {"chat", "achat", "complete", "acomplete", "stream_chat", "astream_chat", "stream_complete", "astream_complete"}
_EMBED_METHODS = {"get_query_embedding", "aget_query_embedding", "get_text_embedding", "aget_text_embedding", "get_text_embedding_batch", "aget_text_embedding_batch"}


class _Entry:
    __slots__ = ("span", "anchor", "frame", "previous")

    def __init__(self, span: Optional[Span], anchor: Optional[Span]) -> None:
        self.span = span
        self.anchor = anchor  # the nearest kept span, for spans left out
        self.frame: Optional[_Frame] = None
        self.previous: Optional[_Frame] = None


def _is(instance: Any, *names: str) -> bool:
    for cls in type(instance).__mro__:
        if cls.__name__ in names:
            return True
    return False


def classify(id_: str, instance: Any) -> Optional[str]:
    """The span kind for a LlamaIndex span, or None to leave it out."""
    qualname = id_.split("-", 1)[0]
    method = qualname.rsplit(".", 1)[-1]
    if instance is None:
        return None
    if method in _LLM_METHODS and _is(instance, "BaseLLM"):
        return "llm"
    if method in _EMBED_METHODS and _is(instance, "BaseEmbedding"):
        return "embedding"
    if method in ("retrieve", "aretrieve") and _is(instance, "BaseRetriever"):
        return "retrieval"
    if method in ("query", "aquery") and _is(instance, "BaseQueryEngine"):
        return "chain"
    if method in ("chat", "achat", "stream_chat", "astream_chat") and _is(instance, "BaseChatEngine"):
        return "chain"
    if method in ("synthesize", "asynthesize") and _is(instance, "BaseSynthesizer"):
        return "chain"
    if method in ("call", "acall") and _is(instance, "BaseTool", "AsyncBaseTool"):
        return "tool"
    if method in ("postprocess_nodes", "apostprocess_nodes") and _is(instance, "BaseNodePostprocessor"):
        return "rerank"
    if method == "run" and _is(instance, "Workflow"):
        return "agent" if _is(instance, "BaseWorkflowAgent", "AgentWorkflow", "BaseAgent") else "chain"
    if method in ("chat", "achat", "query", "aquery", "run", "arun") and _is(instance, "BaseAgent", "BaseAgentRunner", "AgentRunner"):
        return "agent"
    return None


def _query(value: Any) -> Any:
    if isinstance(value, str):
        return value
    return get(value, "query_str") or to_jsonable(value)


def _message(message: Any) -> Dict[str, Any]:
    role = get(message, "role")
    role = getattr(role, "value", role) or "user"
    content = get(message, "content")
    if content is None:
        blocks = get(message, "blocks") or []
        texts = [get(b, "text") for b in blocks if isinstance(get(b, "text"), str)]
        content = "".join(texts) if texts else to_jsonable(blocks)
    return {"role": str(role), "content": content}


def _node(node: Any) -> Dict[str, Any]:
    inner = get(node, "node") or node
    content = None
    getter = getattr(inner, "get_content", None)
    if callable(getter):
        try:
            content = getter()
        except Exception:
            content = None
    out: Dict[str, Any] = {"content": content if content is not None else get(inner, "text")}
    if get(inner, "node_id") or get(inner, "id_"):
        out["id"] = get(inner, "node_id") or get(inner, "id_")
    if get(node, "score") is not None:
        out["score"] = get(node, "score")
    metadata = get(inner, "metadata")
    if metadata:
        out["metadata"] = to_jsonable(metadata)
        source = metadata.get("file_name") or metadata.get("source") if isinstance(metadata, dict) else None
        if source:
            out["source"] = source
    return out


def _model(instance: Any) -> Dict[str, Any]:
    metadata = None
    try:
        metadata = instance.metadata
    except Exception:
        metadata = None
    name = get(metadata, "model_name") or get(instance, "model") or get(instance, "model_name")
    model: Dict[str, Any] = {"provider": provider_from_class(type(instance).__name__) or type(instance).__name__.lower()}
    if name and str(name) != "unknown":
        model["name"] = str(name)
    params = {k: get(instance, k) for k in ("temperature", "max_tokens", "top_p") if isinstance(get(instance, k), (int, float))}
    if params:
        model["parameters"] = params
    return model


def _set_input(span: Span, kind: str, args: Dict[str, Any], instance: Any) -> None:
    if kind == "llm":
        messages = args.get("messages")
        if messages is not None:
            span.set_input([_message(m) for m in messages])
        else:
            prompt = args.get("prompt")
            if prompt is None and args.get("args"):
                prompt = args["args"][0]
            span.set_input(prompt)
    elif kind == "retrieval":
        span.set_retrieval(query=_query(args.get("str_or_query_bundle") or args.get("query_bundle")))
    elif kind == "embedding":
        span.set_input(args.get("query") or args.get("text") or args.get("texts"))
    elif kind == "tool":
        name = get(instance, "metadata", "name")
        call_args = dict(args.get("kwargs") or {})
        if args.get("args"):
            call_args["args"] = list(args["args"])
        span.set_tool(name, arguments=call_args or to_jsonable(args))
    elif kind == "rerank":
        nodes = args.get("nodes") or []
        span.set_input({"query": _query(args.get("query_bundle") or args.get("query_str")), "documents": len(nodes)})
    else:
        for key in ("str_or_query_bundle", "query_bundle", "query", "message", "user_msg", "input"):
            if key in args and args[key] is not None:
                value = args[key]
                span.set_input(_query(value) if key in ("str_or_query_bundle", "query_bundle", "query") else to_jsonable(value))
                return
        kwargs = args.get("kwargs")
        if kwargs:
            span.set_input(to_jsonable(kwargs))


def _usage_of(raw: Any) -> Dict[str, Any]:
    usage = get(raw, "usage")
    if usage is None:
        return {}
    return {
        "input_tokens": get(usage, "prompt_tokens") or get(usage, "input_tokens"),
        "output_tokens": get(usage, "completion_tokens") or get(usage, "output_tokens"),
        "cached_input_tokens": get(usage, "prompt_tokens_details", "cached_tokens") or get(usage, "cache_read_input_tokens"),
    }


def _set_output(span: Span, kind: str, result: Any) -> None:
    if result is None or hasattr(result, "__next__") or hasattr(result, "__anext__"):
        return  # a stream: its content is not known when the span ends
    if kind == "llm":
        message = get(result, "message")
        if message is not None:
            out = _message(message)
            out["role"] = "assistant"
            span.set_output(out)
        elif get(result, "text") is not None:
            span.set_output(get(result, "text"))
        raw = get(result, "raw")
        usage = _usage_of(raw)
        extra = get(result, "additional_kwargs") or {}
        if not usage.get("input_tokens") and isinstance(extra, dict):
            usage = {"input_tokens": extra.get("prompt_tokens"), "output_tokens": extra.get("completion_tokens")}
        if any(usage.values()):
            span.set_usage(**usage)
        if get(raw, "model") and not (span.model or {}).get("name"):
            span.set_model(name=str(get(raw, "model")))
    elif kind == "retrieval":
        span.set_retrieval(documents=[_node(n) for n in result or []])
    elif kind == "embedding":
        count = len(result) if isinstance(result, list) and result and isinstance(result[0], list) else 1
        span.set_output({"count": count})
    elif kind == "tool":
        span.set_tool(result=to_jsonable(get(result, "content") if get(result, "content") is not None else result))
    elif kind == "rerank":
        span.set_output([{"id": get(get(n, "node"), "node_id"), "score": get(n, "score")} for n in result or []])
    else:
        text = get(result, "response")
        if isinstance(text, str):
            span.set_output(text)
            sources = get(result, "source_nodes")
            if sources:
                span.set_attribute("source_nodes", len(sources))
        elif isinstance(result, str):
            span.set_output(result)
        elif not _is(result, "Future", "WorkflowHandler", "Task"):
            span.set_output(to_jsonable(result))


class _HandlerMixin:
    def _caudals_state(self) -> Dict[str, Any]:
        state = self.__dict__.get("_caudals")
        if state is None:
            state = {"spans": {}, "lock": threading.Lock()}
            self.__dict__["_caudals"] = state  # not a pydantic field: kept off the model
        return state

    def new_span(self, id_: str, bound_args: Any, instance: Any = None, parent_span_id: Optional[str] = None, tags: Any = None, **kwargs: Any) -> None:
        return None

    def prepare_to_exit_span(self, id_: str, bound_args: Any, instance: Any = None, result: Any = None, **kwargs: Any) -> None:
        return None

    def prepare_to_drop_span(self, id_: str, bound_args: Any, instance: Any = None, err: Any = None, **kwargs: Any) -> None:
        return None

    def span_enter(self, id_: str, bound_args: Any, instance: Any = None, parent_id: Optional[str] = None, tags: Any = None, **kwargs: Any) -> None:
        if not tracing_on() or getattr(self, "_caudals_disabled", False):
            return
        state = self._caudals_state()
        try:
            with state["lock"]:
                parent = state["spans"].get(parent_id) if parent_id else None
            anchor = (parent.span or parent.anchor) if parent else None
            kind = classify(id_, instance)
            if kind in ("llm", "embedding") and anchor is not None and anchor.kind == kind and not anchor.ended:
                kind = None  # e.g. complete() inside chat(): one span is enough
            if kind is None:
                with state["lock"]:
                    state["spans"][id_] = _Entry(None, anchor)
                return
            qualname = id_.split("-", 1)[0]
            model = _model(instance) if kind in ("llm", "embedding") else None
            name = qualname
            if kind == "llm" and model and model.get("name"):
                name = "%s %s" % (qualname.rsplit(".", 1)[-1], model["name"])
            elif kind == "tool":
                name = str(get(instance, "metadata", "name") or qualname)
            span = start_span(kind, name, parent=anchor if anchor is not None else UNSET, model=model)
            if kind == "agent":
                span.set_agent(str(get(instance, "name") or type(instance).__name__))
            _set_input(span, kind, dict(getattr(bound_args, "arguments", {}) or {}), instance)
            entry = _Entry(span, anchor)
            entry.frame, entry.previous = set_current(span.trace, span)
            with state["lock"]:
                state["spans"][id_] = entry
        except Exception as exc:
            logger.debug("Caudals: LlamaIndex span_enter failed: %s", exc)

    def _close(self, id_: str, result: Any = None, err: Optional[BaseException] = None) -> None:
        state = self._caudals_state()
        with state["lock"]:
            entry = state["spans"].pop(id_, None)
        if entry is None or entry.span is None:
            return
        if entry.frame is not None:
            previous = entry.previous
            if previous is not None and previous.span is not None and previous.span.ended:
                previous = None
            restore_current(entry.frame, previous)
        try:
            if err is None:
                _set_output(entry.span, entry.span.kind, result)
        except Exception as exc:
            logger.debug("Caudals: could not read a LlamaIndex result: %s", exc)
        entry.span.end(error=err)

    def span_exit(self, id_: str, bound_args: Any, instance: Any = None, result: Any = None, **kwargs: Any) -> None:
        self._close(id_, result=result)

    def span_drop(self, id_: str, bound_args: Any, instance: Any = None, err: Optional[BaseException] = None, **kwargs: Any) -> None:
        self._close(id_, err=err)


_handler: Any = None


def handler_class() -> type:
    from llama_index.core.instrumentation.span_handlers import BaseSpanHandler  # type: ignore[import-not-found]

    return type("CaudalsSpanHandler", (_HandlerMixin, BaseSpanHandler), {"__module__": __name__})


def patch(module: ModuleType) -> None:
    global _handler
    if _handler is not None:
        return
    try:
        from llama_index.core.instrumentation import get_dispatcher  # type: ignore[import-not-found]

        _handler = handler_class()()
        get_dispatcher().add_span_handler(_handler)
    except Exception as exc:
        logger.debug("Caudals: could not add the LlamaIndex span handler: %s", exc)
        _handler = None


def unpatch() -> None:
    global _handler
    if _handler is None:
        return
    try:
        from llama_index.core.instrumentation import get_dispatcher  # type: ignore[import-not-found]

        handlers: List[Any] = get_dispatcher().span_handlers
        if _handler in handlers:
            handlers.remove(_handler)
    except Exception:
        pass
    _handler = None
