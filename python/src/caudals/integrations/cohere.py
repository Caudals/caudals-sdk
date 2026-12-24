"""Cohere (``cohere`` 5.x to 7.x): v2 chat, chat_stream, embed and rerank, and
the v1 client's chat, embed and rerank, sync and async."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Dict, List, Optional

from .._serialize import is_given, to_jsonable
from .._tracing import Span
from ._patch import Call, call_wrapper, get, given, message_text, unwrap, wrap

GROUP = "cohere"
WATCH = ("cohere",)
PARAMS = ("temperature", "max_tokens", "p", "k", "seed", "stop_sequences", "frequency_penalty", "presence_penalty", "response_format", "safety_mode", "tool_choice", "thinking")


def _message(item: Any) -> Dict[str, Any]:
    content = get(item, "content")
    out: Dict[str, Any] = {"role": get(item, "role") or "user", "content": message_text(to_jsonable(content))}
    calls = get(item, "tool_calls")
    if calls:
        out["tool_calls"] = [
            {"id": get(c, "id"), "name": get(c, "function", "name"), "arguments": to_jsonable(get(c, "function", "arguments"))}
            for c in calls
        ]
    if get(item, "tool_call_id"):
        out["tool_call_id"] = get(item, "tool_call_id")
    return out


def _model(model: Any, kwargs: dict) -> Dict[str, Any]:
    params = {k: to_jsonable(v) for k, v in given(kwargs, *PARAMS).items()}
    return {"provider": "cohere", "name": model if model and is_given(model) else None, "parameters": params or None}


def v2_chat_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = kwargs.get("model", args[0] if args else None)
    messages = kwargs.get("messages", args[1] if len(args) > 1 else None) or []
    tools = kwargs.get("tools")
    documents = kwargs.get("documents")
    attributes = {}
    if tools and is_given(tools):
        attributes["tools"] = to_jsonable(tools)
    if documents and is_given(documents):
        attributes["documents"] = len(documents)
    return {
        "name": "chat %s" % model if model else "chat",
        "input": [_message(m) for m in messages],
        "model": _model(model, kwargs),
        "attributes": attributes or None,
        "stream": False,
    }


def v2_stream_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    req = v2_chat_request(instance, args, kwargs)
    req["stream"] = True
    return req


def set_usage(span: Span, usage: Any) -> None:
    if usage is None:
        return
    tokens = get(usage, "tokens")
    billed = get(usage, "billed_units")
    span.set_usage(
        input_tokens=get(tokens, "input_tokens") or get(billed, "input_tokens"),
        output_tokens=get(tokens, "output_tokens") or get(billed, "output_tokens"),
        cached_input_tokens=get(usage, "cached_tokens"),
    )


def v2_chat_response(span: Span, result: Any) -> None:
    message = get(result, "message")
    if message is not None:
        out = _message(message)
        out["role"] = "assistant"
        span.set_output(out)
    if get(result, "finish_reason"):
        span.set_attribute("finish_reason", str(get(result, "finish_reason")))
    set_usage(span, get(result, "usage"))


class V2StreamAccumulator:
    def __init__(self) -> None:
        self.texts: List[str] = []
        self.calls: List[Dict[str, Any]] = []
        self.usage: Any = None
        self.finish: Optional[str] = None

    def add(self, event: Any) -> None:
        kind = get(event, "type")
        if kind == "content-delta":
            text = get(event, "delta", "message", "content", "text")
            if isinstance(text, str):
                self.texts.append(text)
        elif kind == "tool-call-start":
            call = get(event, "delta", "message", "tool_calls")
            if call is not None:
                self.calls.append({"id": get(call, "id"), "name": get(call, "function", "name"), "arguments": get(call, "function", "arguments") or ""})
        elif kind == "tool-call-delta" and self.calls:
            part = get(event, "delta", "message", "tool_calls", "function", "arguments")
            if isinstance(part, str):
                self.calls[-1]["arguments"] += part
        elif kind == "message-end":
            self.usage = get(event, "delta", "usage")
            if get(event, "delta", "finish_reason"):
                self.finish = str(get(event, "delta", "finish_reason"))

    def apply(self, span: Span) -> None:
        out: Dict[str, Any] = {"role": "assistant", "content": "".join(self.texts)}
        if self.calls:
            out["tool_calls"] = self.calls
        span.set_output(out)
        if self.finish:
            span.set_attribute("finish_reason", self.finish)
        set_usage(span, self.usage)


def v1_chat_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    message = kwargs.get("message", args[0] if args else None)
    model = kwargs.get("model")
    messages = []
    preamble = kwargs.get("preamble")
    if preamble and is_given(preamble):
        messages.append({"role": "system", "content": preamble})
    for item in kwargs.get("chat_history") or []:
        role = str(get(item, "role") or "user").lower()
        messages.append({"role": {"chatbot": "assistant"}.get(role, role), "content": get(item, "message")})
    messages.append({"role": "user", "content": message})
    return {"name": "chat %s" % model if model and is_given(model) else "chat", "input": messages, "model": _model(model, kwargs), "stream": False}


def v1_stream_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    req = v1_chat_request(instance, args, kwargs)
    req["stream"] = True
    return req


def v1_chat_response(span: Span, result: Any) -> None:
    span.set_output({"role": "assistant", "content": get(result, "text")})
    meta = get(result, "meta")
    if meta is not None:
        set_usage(span, meta)


class V1StreamAccumulator:
    def __init__(self) -> None:
        self.texts: List[str] = []
        self.usage: Any = None

    def add(self, event: Any) -> None:
        kind = get(event, "event_type")
        if kind == "text-generation" and isinstance(get(event, "text"), str):
            self.texts.append(get(event, "text"))
        elif kind == "stream-end":
            self.usage = get(event, "response", "meta")

    def apply(self, span: Span) -> None:
        span.set_output({"role": "assistant", "content": "".join(self.texts)})
        set_usage(span, self.usage)


def embed_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = kwargs.get("model")
    texts = kwargs.get("texts") or kwargs.get("inputs")
    return {"name": "embed %s" % model if model and is_given(model) else "embed", "input": to_jsonable(texts), "model": _model(model, {})}


def embed_response(span: Span, result: Any) -> None:
    embeddings = get(result, "embeddings")
    count = None
    if isinstance(embeddings, list):
        count = len(embeddings)
    else:
        for value in (to_jsonable(embeddings) or {}).values() if embeddings is not None else []:
            if isinstance(value, list):
                count = len(value)
                break
    span.set_output({"count": count})
    set_usage(span, get(result, "meta"))


def rerank_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = kwargs.get("model")
    documents = kwargs.get("documents") or []
    return {
        "name": "rerank %s" % model if model and is_given(model) else "rerank",
        "input": {"query": kwargs.get("query"), "documents": len(documents)},
        "model": _model(model, given(kwargs, "top_n")),
    }


def rerank_response(span: Span, result: Any) -> None:
    span.set_output([{"index": get(r, "index"), "relevance_score": get(r, "relevance_score")} for r in get(result, "results") or []])
    set_usage(span, get(result, "meta"))


V2_CHAT = Call(v2_chat_request, v2_chat_response, accumulator=V2StreamAccumulator)
V2_STREAM = Call(v2_stream_request, v2_chat_response, accumulator=V2StreamAccumulator)
V1_CHAT = Call(v1_chat_request, v1_chat_response, accumulator=V1StreamAccumulator)
V1_STREAM = Call(v1_stream_request, v1_chat_response, accumulator=V1StreamAccumulator)
EMBED = Call(embed_request, embed_response, kind="embedding")
RERANK = Call(rerank_request, rerank_response, kind="rerank")


def patch(module: ModuleType) -> None:
    import importlib

    def load(name: str) -> Any:
        try:
            return importlib.import_module(name)
        except Exception:
            return None

    v2 = load("cohere.v2.client")
    for cls_name in ("V2Client", "AsyncV2Client"):
        cls = getattr(v2, cls_name, None) if v2 else None
        if cls is not None:
            wrap(GROUP, cls, "chat", call_wrapper(V2_CHAT))
            wrap(GROUP, cls, "chat_stream", call_wrapper(V2_STREAM))
            wrap(GROUP, cls, "embed", call_wrapper(EMBED))
            wrap(GROUP, cls, "rerank", call_wrapper(RERANK))
    v1 = load("cohere.base_client")
    for cls_name in ("BaseCohere", "AsyncBaseCohere"):
        cls = getattr(v1, cls_name, None) if v1 else None
        if cls is not None:
            wrap(GROUP, cls, "chat", call_wrapper(V1_CHAT))
            wrap(GROUP, cls, "chat_stream", call_wrapper(V1_STREAM))
            wrap(GROUP, cls, "embed", call_wrapper(EMBED))
            wrap(GROUP, cls, "rerank", call_wrapper(RERANK))


def unpatch() -> None:
    unwrap(GROUP)
