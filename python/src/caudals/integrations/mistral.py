"""Mistral (``mistralai`` 1.x to 3.x): chat complete and stream, sync and
async (``parse`` goes through ``complete``), and embeddings."""

from __future__ import annotations

import json
from types import ModuleType
from typing import Any, Dict, List, Optional

from .._serialize import is_given, to_jsonable
from .._tracing import Span
from ._patch import Call, call_wrapper, get, given, message_text, unwrap, wrap

GROUP = "mistral"
WATCH = ("mistralai",)
PARAMS = ("temperature", "top_p", "max_tokens", "stop", "random_seed", "response_format", "tool_choice", "parallel_tool_calls", "presence_penalty", "frequency_penalty", "n", "prompt_mode", "safe_prompt")


def _arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return to_jsonable(value)


def message(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        out = {"role": item.get("role", "user"), "content": message_text(to_jsonable(item.get("content")))}
    else:
        out = {"role": get(item, "role") or "user", "content": message_text(to_jsonable(get(item, "content")))}
    calls = get(item, "tool_calls")
    if calls and is_given(calls):
        out["tool_calls"] = [
            {"id": get(c, "id"), "name": get(c, "function", "name"), "arguments": _arguments(get(c, "function", "arguments"))}
            for c in calls
        ]
    if get(item, "tool_call_id") and is_given(get(item, "tool_call_id")):
        out["tool_call_id"] = get(item, "tool_call_id")
    return out


def chat_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = kwargs.get("model", args[0] if args else None)
    messages = kwargs.get("messages", args[1] if len(args) > 1 else None) or []
    params = {k: to_jsonable(v) for k, v in given(kwargs, *PARAMS).items()}
    tools = kwargs.get("tools")
    return {
        "name": "chat %s" % model if model else "chat",
        "input": [message(m) for m in messages],
        "model": {"provider": "mistral", "name": model, "parameters": params or None},
        "attributes": {"tools": to_jsonable(tools)} if tools and is_given(tools) else None,
        "stream": False,
    }


def stream_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    req = chat_request(instance, args, kwargs)
    req["stream"] = True
    return req


def set_usage(span: Span, usage: Any) -> None:
    if usage is None:
        return
    span.set_usage(
        input_tokens=get(usage, "prompt_tokens"),
        output_tokens=get(usage, "completion_tokens"),
        cached_input_tokens=get(usage, "prompt_tokens_details", "cached_tokens"),
    )


def chat_response(span: Span, result: Any) -> None:
    choices = get(result, "choices") or []
    if choices:
        out = message(get(choices[0], "message") or {})
        out["role"] = "assistant"
        span.set_output(out)
        if get(choices[0], "finish_reason"):
            span.set_attribute("finish_reason", str(get(choices[0], "finish_reason")))
    if get(result, "model"):
        span.set_model(name=get(result, "model"))
    set_usage(span, get(result, "usage"))


class ChatAccumulator:
    def __init__(self) -> None:
        self.texts: List[str] = []
        self.calls: Dict[int, Dict[str, Any]] = {}
        self.usage: Any = None
        self.model: Optional[str] = None
        self.finish: Optional[str] = None

    def add(self, event: Any) -> None:
        chunk = get(event, "data") or event
        for choice in get(chunk, "choices") or []:
            delta = get(choice, "delta")
            content = message_text(to_jsonable(get(delta, "content")))
            if isinstance(content, str):
                self.texts.append(content)
            for index, call in enumerate(get(delta, "tool_calls") or []):
                slot = self.calls.setdefault(get(call, "index", default=index), {"id": None, "name": None, "arguments": ""})
                slot["id"] = get(call, "id") or slot["id"]
                slot["name"] = get(call, "function", "name") or slot["name"]
                arguments = get(call, "function", "arguments")
                if isinstance(arguments, str):
                    slot["arguments"] += arguments
                elif arguments is not None:
                    slot["arguments"] = arguments
            if get(choice, "finish_reason"):
                self.finish = str(get(choice, "finish_reason"))
        if get(chunk, "usage") is not None:
            self.usage = get(chunk, "usage")
        if get(chunk, "model"):
            self.model = get(chunk, "model")

    def apply(self, span: Span) -> None:
        out: Dict[str, Any] = {"role": "assistant", "content": "".join(self.texts)}
        if self.calls:
            out["tool_calls"] = [dict(c, arguments=_arguments(c["arguments"])) for _, c in sorted(self.calls.items())]
        span.set_output(out)
        if self.model:
            span.set_model(name=self.model)
        if self.finish:
            span.set_attribute("finish_reason", self.finish)
        set_usage(span, self.usage)


def embeddings_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = kwargs.get("model", args[0] if args else None)
    inputs = kwargs.get("inputs", args[1] if len(args) > 1 else None)
    return {"name": "embeddings %s" % model if model else "embeddings", "input": to_jsonable(inputs), "model": {"provider": "mistral", "name": model}}


def embeddings_response(span: Span, result: Any) -> None:
    data = get(result, "data") or []
    first = get(data[0], "embedding") if data else None
    span.set_output({"count": len(data), "dimensions": len(first) if isinstance(first, list) else None})
    span.set_usage(input_tokens=get(result, "usage", "prompt_tokens"))


CHAT = Call(chat_request, chat_response, accumulator=ChatAccumulator)
STREAM = Call(stream_request, chat_response, accumulator=ChatAccumulator)
EMBEDDINGS = Call(embeddings_request, embeddings_response, kind="embedding")


def patch(module: ModuleType) -> None:
    import importlib

    def load(*names: str) -> Any:
        for name in names:
            try:
                return importlib.import_module(name)
            except Exception:
                continue
        return None

    chat = load("mistralai.client.chat", "mistralai.chat")
    cls = getattr(chat, "Chat", None) if chat else None
    if cls is not None:
        wrap(GROUP, cls, "complete", call_wrapper(CHAT))
        wrap(GROUP, cls, "complete_async", call_wrapper(CHAT))
        wrap(GROUP, cls, "stream", call_wrapper(STREAM))
        wrap(GROUP, cls, "stream_async", call_wrapper(STREAM))
    embeddings = load("mistralai.client.embeddings", "mistralai.embeddings")
    cls = getattr(embeddings, "Embeddings", None) if embeddings else None
    if cls is not None:
        wrap(GROUP, cls, "create", call_wrapper(EMBEDDINGS))
        wrap(GROUP, cls, "create_async", call_wrapper(EMBEDDINGS))


def unpatch() -> None:
    unwrap(GROUP)
