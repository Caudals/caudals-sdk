"""Anthropic: ``messages.create`` (with ``stream=True``) and the
``messages.stream()`` helper, sync and async."""

from __future__ import annotations

import functools
from types import ModuleType
from typing import Any, Dict, List, Optional

from .._log import logger
from .._serialize import is_given
from .._tracing import Span, get_current_span, start_span
from ._patch import Call, call_wrapper, get, given, message_text, provider_from_url, tracing_on, unwrap, wrap

GROUP = "anthropic"
WATCH = ("anthropic",)

PARAMS = ("max_tokens", "temperature", "top_p", "top_k", "stop_sequences", "thinking", "tool_choice", "service_tier")


def messages_request(instance: Any, args: tuple, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    model = kwargs.get("model")
    messages: List[Any] = []
    system = kwargs.get("system")
    if is_given(system):
        messages.append({"role": "system", "content": message_text(system)})
    if is_given(kwargs.get("messages")):
        messages.extend(list(kwargs["messages"]))
    attributes = {}
    if is_given(kwargs.get("tools")):
        attributes["tools"] = kwargs["tools"]
    client = getattr(instance, "_client", None)
    return {
        "name": "chat %s" % model if model else "chat",
        "input": messages,
        "model": {
            "provider": provider_from_url(getattr(client, "base_url", None), "anthropic"),
            "name": model,
            "parameters": given(kwargs, *PARAMS),
        },
        "attributes": attributes,
        "stream": kwargs.get("stream") is True,
    }


def set_usage(span: Span, usage: Any) -> None:
    if usage is None:
        return
    base = get(usage, "input_tokens")
    read = get(usage, "cache_read_input_tokens") or 0
    created = get(usage, "cache_creation_input_tokens") or 0
    # Anthropic counts cached input apart; Caudals' input_tokens includes it.
    span.set_usage(
        input_tokens=(base or 0) + read + created if base is not None else None,
        output_tokens=get(usage, "output_tokens"),
        cached_input_tokens=read or None,
    )
    if created:
        span.set_attribute("cache_creation_input_tokens", created)


def output_from_content(content: Any) -> Dict[str, Any]:
    texts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for block in content or []:
        kind = get(block, "type")
        if kind == "text":
            texts.append(get(block, "text") or "")
        elif kind in ("tool_use", "server_tool_use"):
            tool_calls.append({"id": get(block, "id"), "name": get(block, "name"), "arguments": get(block, "input")})
    output: Dict[str, Any] = {"role": "assistant", "content": "".join(texts) or None}
    if tool_calls:
        output["tool_calls"] = tool_calls
    return output


def messages_response(span: Span, result: Any) -> None:
    if result is None:
        return
    span.set_output(output_from_content(get(result, "content")))
    if get(result, "model"):
        span.set_model(name=get(result, "model"))
    if get(result, "id"):
        span.set_attribute("response_id", get(result, "id"))
    if get(result, "stop_reason"):
        span.set_attribute("stop_reason", get(result, "stop_reason"))
    set_usage(span, get(result, "usage"))


class MessagesAccumulator:
    def __init__(self) -> None:
        self.blocks: Dict[int, Dict[str, Any]] = {}
        self.model: Optional[str] = None
        self.id: Optional[str] = None
        self.stop_reason: Optional[str] = None
        self.usage: Dict[str, Any] = {}

    def add(self, event: Any) -> None:
        kind = get(event, "type")
        if kind == "message_start":
            message = get(event, "message")
            self.model = get(message, "model")
            self.id = get(message, "id")
            self._merge_usage(get(message, "usage"))
        elif kind == "content_block_start":
            block = get(event, "content_block")
            index = get(event, "index") or 0
            if get(block, "type") in ("tool_use", "server_tool_use"):
                self.blocks[index] = {"type": "tool_use", "id": get(block, "id"), "name": get(block, "name"), "json": ""}
            else:
                self.blocks[index] = {"type": get(block, "type") or "text", "text": get(block, "text") or ""}
        elif kind == "content_block_delta":
            index = get(event, "index") or 0
            delta = get(event, "delta")
            block = self.blocks.setdefault(index, {"type": "text", "text": ""})
            if get(delta, "type") == "text_delta":
                block["text"] = block.get("text", "") + (get(delta, "text") or "")
            elif get(delta, "type") == "input_json_delta":
                block["json"] = block.get("json", "") + (get(delta, "partial_json") or "")
        elif kind == "message_delta":
            self.stop_reason = get(event, "delta", "stop_reason") or self.stop_reason
            self._merge_usage(get(event, "usage"))

    def _merge_usage(self, usage: Any) -> None:
        for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            value = get(usage, key)
            if value is not None:
                self.usage[key] = value

    def apply(self, span: Span) -> None:
        import json

        content = []
        for index in sorted(self.blocks):
            block = self.blocks[index]
            if block["type"] == "tool_use":
                try:
                    arguments = json.loads(block.get("json") or "{}")
                except ValueError:
                    arguments = block.get("json")
                content.append({"type": "tool_use", "id": block.get("id"), "name": block.get("name"), "input": arguments})
            elif block["type"] == "text":
                content.append({"type": "text", "text": block.get("text", "")})
        span.set_output(output_from_content(content))
        if self.model:
            span.set_model(name=self.model)
        if self.id:
            span.set_attribute("response_id", self.id)
        if self.stop_reason:
            span.set_attribute("stop_reason", self.stop_reason)
        if self.usage:
            set_usage(span, self.usage)


MESSAGES = Call(messages_request, messages_response, accumulator=MessagesAccumulator)


class _StreamManager:
    """Wraps ``MessageStreamManager``: the span covers the ``with`` block and
    reads the final message snapshot when it ends."""

    def __init__(self, manager: Any, req: Dict[str, Any]) -> None:
        self._manager = manager
        self._req = req
        self._span: Optional[Span] = None
        self._stream: Any = None

    def _start(self) -> None:
        try:
            self._span = start_span("llm", self._req["name"], input=self._req["input"], model=self._req["model"], attributes=self._req.get("attributes"))
        except Exception as exc:
            logger.debug("Caudals: could not start an Anthropic stream span: %s", exc)

    def _end(self, error: Optional[BaseException]) -> None:
        span = self._span
        if span is None:
            return
        try:
            snapshot = getattr(self._stream, "current_message_snapshot", None)
            messages_response(span, snapshot)
        except Exception:
            pass
        span.end(error=error if isinstance(error, Exception) else None)

    def __enter__(self) -> Any:
        self._start()
        self._stream = self._manager.__enter__()
        return self._stream

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        self._end(exc)
        return self._manager.__exit__(exc_type, exc, tb)

    async def __aenter__(self) -> Any:
        self._start()
        self._stream = await self._manager.__aenter__()
        return self._stream

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        self._end(exc)
        return await self._manager.__aexit__(exc_type, exc, tb)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)


def _stream_factory(original: Any) -> Any:
    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        manager = original(self, *args, **kwargs)
        if not tracing_on():
            return manager
        current = get_current_span()
        if current is not None and current.kind == "llm" and not current.ended:
            return manager
        try:
            req = messages_request(self, args, kwargs)
        except Exception:
            return manager
        return _StreamManager(manager, req)

    return wrapper


def patch(module: ModuleType) -> None:
    import importlib

    try:
        messages = importlib.import_module("anthropic.resources.messages")
    except Exception:
        return
    for cls_name in ("Messages", "AsyncMessages"):
        cls = getattr(messages, cls_name, None)
        if cls is None:
            continue
        wrap(GROUP, cls, "create", call_wrapper(MESSAGES))
        wrap(GROUP, cls, "stream", _stream_factory)
        wrap(GROUP, cls, "parse", call_wrapper(MESSAGES))
    try:
        beta = importlib.import_module("anthropic.resources.beta.messages")
    except Exception:
        beta = None
    if beta is not None:
        for cls_name in ("Messages", "AsyncMessages"):
            cls = getattr(beta, cls_name, None)
            if cls is not None:
                wrap(GROUP, cls, "create", call_wrapper(MESSAGES))
                wrap(GROUP, cls, "stream", _stream_factory)


def unpatch() -> None:
    unwrap(GROUP)
