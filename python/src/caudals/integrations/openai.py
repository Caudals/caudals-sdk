"""OpenAI: chat completions (``create``, ``parse``, streams and the ``stream()``
helper), the Responses API and embeddings, sync and async. Also covers
OpenAI-compatible gateways reached through the ``openai`` client (Azure,
OpenRouter, Groq, vLLM...), named after the client's base URL."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Dict, List, Optional

from .._serialize import is_given
from .._tracing import Span
from ._patch import Call, call_wrapper, get, given, provider_from_url, unwrap, wrap

GROUP = "openai"
WATCH = ("openai",)

CHAT_PARAMS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "stop",
    "n",
    "reasoning_effort",
    "response_format",
    "tool_choice",
    "parallel_tool_calls",
    "service_tier",
    "verbosity",
)
RESPONSES_PARAMS = (
    "temperature",
    "top_p",
    "max_output_tokens",
    "reasoning",
    "tool_choice",
    "parallel_tool_calls",
    "text",
    "truncation",
    "service_tier",
    "previous_response_id",
)


def _provider(instance: Any) -> str:
    client = getattr(instance, "_client", None)
    return provider_from_url(getattr(client, "base_url", None), "openai")


def _parsed(result: Any) -> Any:
    """Read the parsed body of a ``with_raw_response`` result."""
    if type(result).__name__ in ("LegacyAPIResponse", "APIResponse"):
        parse = getattr(result, "parse", None)
        if callable(parse):
            try:
                return parse()
            except Exception:
                return None
    return result


# -- chat completions --------------------------------------------------------


def chat_request(instance: Any, args: tuple, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    model = kwargs.get("model")
    attributes = {}
    if is_given(kwargs.get("tools")):
        attributes["tools"] = kwargs["tools"]
    messages = kwargs.get("messages")
    return {
        "name": "chat %s" % model if model else "chat",
        "input": list(messages) if is_given(messages) else None,
        "model": {"provider": _provider(instance), "name": model, "parameters": given(kwargs, *CHAT_PARAMS)},
        "attributes": attributes,
        "stream": kwargs.get("stream") is True,
    }


def chat_message(message: Any) -> Optional[Dict[str, Any]]:
    if message is None:
        return None
    out: Dict[str, Any] = {"role": get(message, "role") or "assistant", "content": get(message, "content")}
    tool_calls = get(message, "tool_calls")
    if tool_calls:
        out["tool_calls"] = [
            {
                "id": get(call, "id"),
                "name": get(call, "function", "name"),
                "arguments": get(call, "function", "arguments"),
            }
            for call in tool_calls
        ]
    refusal = get(message, "refusal")
    if refusal:
        out["refusal"] = refusal
    return out


def chat_usage(span: Span, usage: Any) -> None:
    if usage is None:
        return
    span.set_usage(
        input_tokens=get(usage, "prompt_tokens"),
        output_tokens=get(usage, "completion_tokens"),
        cached_input_tokens=get(usage, "prompt_tokens_details", "cached_tokens"),
        reasoning_tokens=get(usage, "completion_tokens_details", "reasoning_tokens"),
    )


def chat_response(span: Span, result: Any) -> None:
    result = _parsed(result)
    if result is None:
        return
    choices = get(result, "choices") or []
    messages = [chat_message(get(choice, "message")) for choice in choices]
    if messages:
        span.set_output(messages[0] if len(messages) == 1 else messages)
    reasons = [get(c, "finish_reason") for c in choices if get(c, "finish_reason")]
    if reasons:
        span.set_attribute("finish_reason", reasons[0] if len(reasons) == 1 else reasons)
    if get(result, "model"):
        span.set_model(name=get(result, "model"))
    if get(result, "id"):
        span.set_attribute("response_id", get(result, "id"))
    chat_usage(span, get(result, "usage"))


class ChatAccumulator:
    def __init__(self) -> None:
        self.parts: List[str] = []
        self.tool_calls: Dict[int, Dict[str, Any]] = {}
        self.finish: Optional[str] = None
        self.usage: Any = None
        self.model: Optional[str] = None
        self.id: Optional[str] = None

    def add(self, chunk: Any) -> None:
        self.model = self.model or get(chunk, "model")
        self.id = self.id or get(chunk, "id")
        if get(chunk, "usage") is not None:
            self.usage = get(chunk, "usage")
        for choice in get(chunk, "choices") or []:
            if (get(choice, "index") or 0) != 0:
                continue
            delta = get(choice, "delta")
            text = get(delta, "content")
            if text:
                self.parts.append(text)
            for call in get(delta, "tool_calls") or []:
                entry = self.tool_calls.setdefault(get(call, "index") or 0, {"id": None, "name": None, "arguments": ""})
                entry["id"] = entry["id"] or get(call, "id")
                if get(call, "function", "name"):
                    entry["name"] = get(call, "function", "name")
                if get(call, "function", "arguments"):
                    entry["arguments"] += get(call, "function", "arguments")
            if get(choice, "finish_reason"):
                self.finish = get(choice, "finish_reason")

    def apply(self, span: Span) -> None:
        output: Dict[str, Any] = {"role": "assistant", "content": "".join(self.parts) or None}
        if self.tool_calls:
            output["tool_calls"] = [self.tool_calls[k] for k in sorted(self.tool_calls)]
        span.set_output(output)
        if self.finish:
            span.set_attribute("finish_reason", self.finish)
        if self.model:
            span.set_model(name=self.model)
        if self.id:
            span.set_attribute("response_id", self.id)
        chat_usage(span, self.usage)


# -- Responses API -----------------------------------------------------------


def responses_request(instance: Any, args: tuple, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    model = kwargs.get("model")
    messages: List[Any] = []
    if is_given(kwargs.get("instructions")):
        messages.append({"role": "system", "content": kwargs["instructions"]})
    value = kwargs.get("input")
    if isinstance(value, str):
        messages.append({"role": "user", "content": value})
    elif is_given(value):
        messages.extend(list(value))
    attributes = {}
    if is_given(kwargs.get("tools")):
        attributes["tools"] = kwargs["tools"]
    return {
        "name": "chat %s" % model if model else "chat",
        "input": messages,
        "model": {"provider": _provider(instance), "name": model, "parameters": given(kwargs, *RESPONSES_PARAMS)},
        "attributes": attributes,
        "stream": kwargs.get("stream") is True,
    }


def responses_output(result: Any) -> Dict[str, Any]:
    texts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for item in get(result, "output") or []:
        kind = get(item, "type")
        if kind == "message":
            for part in get(item, "content") or []:
                if get(part, "type") == "output_text":
                    texts.append(get(part, "text") or "")
        elif kind == "function_call":
            tool_calls.append({"id": get(item, "call_id"), "name": get(item, "name"), "arguments": get(item, "arguments")})
        elif isinstance(kind, str) and kind.endswith("_call"):
            tool_calls.append({"id": get(item, "id"), "name": kind[: -len("_call")]})
    text = get(result, "output_text")
    content = text if isinstance(text, str) and text else ("".join(texts) or None)
    output: Dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        output["tool_calls"] = tool_calls
    return output


def responses_response(span: Span, result: Any) -> None:
    result = _parsed(result)
    if result is None:
        return
    span.set_output(responses_output(result))
    if get(result, "model"):
        span.set_model(name=get(result, "model"))
    if get(result, "id"):
        span.set_attribute("response_id", get(result, "id"))
    if get(result, "status") and get(result, "status") != "completed":
        span.set_attribute("response_status", get(result, "status"))
    error = get(result, "error")
    if error:
        span.set_error({"type": get(error, "code") or "ResponseError", "message": get(error, "message") or ""})
    usage = get(result, "usage")
    if usage is not None:
        span.set_usage(
            input_tokens=get(usage, "input_tokens"),
            output_tokens=get(usage, "output_tokens"),
            cached_input_tokens=get(usage, "input_tokens_details", "cached_tokens"),
            reasoning_tokens=get(usage, "output_tokens_details", "reasoning_tokens"),
        )


class ResponsesAccumulator:
    def __init__(self) -> None:
        self.parts: List[str] = []
        self.final: Any = None

    def add(self, event: Any) -> None:
        kind = get(event, "type")
        if kind == "response.output_text.delta":
            self.parts.append(get(event, "delta") or "")
        elif kind in ("response.completed", "response.incomplete", "response.failed"):
            self.final = get(event, "response")

    def apply(self, span: Span) -> None:
        if self.final is not None:
            responses_response(span, self.final)
        else:
            span.set_output({"role": "assistant", "content": "".join(self.parts) or None})


# -- embeddings ---------------------------------------------------------------


def embeddings_request(instance: Any, args: tuple, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    model = kwargs.get("model")
    return {
        "name": "embeddings %s" % model if model else "embeddings",
        "input": kwargs.get("input"),
        "model": {"provider": _provider(instance), "name": model, "parameters": given(kwargs, "dimensions", "encoding_format")},
    }


def embeddings_response(span: Span, result: Any) -> None:
    result = _parsed(result)
    data = get(result, "data") or []
    first = get(data[0], "embedding") if data else None
    span.set_output({"count": len(data), "dimensions": len(first) if isinstance(first, list) else None})
    if get(result, "model"):
        span.set_model(name=get(result, "model"))
    span.set_usage(input_tokens=get(result, "usage", "prompt_tokens"))


CHAT = Call(chat_request, chat_response, accumulator=ChatAccumulator)
RESPONSES = Call(responses_request, responses_response, accumulator=ResponsesAccumulator)
EMBEDDINGS = Call(embeddings_request, embeddings_response, kind="embedding")


def patch(module: ModuleType) -> None:
    import importlib

    def load(name: str) -> Any:
        try:
            return importlib.import_module(name)
        except Exception:
            return None

    chat = load("openai.resources.chat.completions")
    if chat is not None:
        for cls_name in ("Completions", "AsyncCompletions"):
            cls = getattr(chat, cls_name, None)
            if cls is not None:
                wrap(GROUP, cls, "create", call_wrapper(CHAT))
                wrap(GROUP, cls, "parse", call_wrapper(CHAT))
    beta = load("openai.resources.beta.chat.completions")
    if beta is not None:
        for cls_name in ("Completions", "AsyncCompletions"):
            cls = getattr(beta, cls_name, None)
            if cls is not None:
                wrap(GROUP, cls, "parse", call_wrapper(CHAT))
    responses = load("openai.resources.responses")
    if responses is not None:
        for cls_name in ("Responses", "AsyncResponses"):
            cls = getattr(responses, cls_name, None)
            if cls is not None:
                wrap(GROUP, cls, "create", call_wrapper(RESPONSES))
                wrap(GROUP, cls, "parse", call_wrapper(RESPONSES))
    embeddings = load("openai.resources.embeddings")
    if embeddings is not None:
        for cls_name in ("Embeddings", "AsyncEmbeddings"):
            cls = getattr(embeddings, cls_name, None)
            if cls is not None:
                wrap(GROUP, cls, "create", call_wrapper(EMBEDDINGS))


def unpatch() -> None:
    unwrap(GROUP)
