"""LiteLLM: ``litellm.completion``, ``acompletion``, ``embedding`` and
``aembedding`` (streams included), named after the provider LiteLLM routed to
and with LiteLLM's cost when it computes one.

The module functions are patched when ``litellm`` is imported, so code that
ran ``from litellm import completion`` before ``caudals.init()`` keeps the
unpatched function: call ``caudals.init()`` first, or use ``litellm.completion``.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, Dict, List, Optional

from .._serialize import to_jsonable
from .._tracing import Span
from ._patch import Call, call_wrapper, get, given, message_text, unwrap, wrap

GROUP = "litellm"
WATCH = ("litellm",)
PARAMS = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "stop", "seed", "n", "presence_penalty", "frequency_penalty", "response_format", "tool_choice", "reasoning_effort")


def _provider(model: Any, kwargs: Dict[str, Any]) -> Optional[str]:
    if kwargs.get("custom_llm_provider"):
        return str(kwargs["custom_llm_provider"])
    text = str(model or "")
    if "/" in text:
        return text.split("/", 1)[0]
    return None


def _message(item: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"role": get(item, "role") or "user", "content": message_text(to_jsonable(get(item, "content")))}
    calls = get(item, "tool_calls")
    if calls:
        out["tool_calls"] = [
            {"id": get(c, "id"), "name": get(c, "function", "name"), "arguments": to_jsonable(get(c, "function", "arguments"))}
            for c in calls
        ]
    if get(item, "tool_call_id"):
        out["tool_call_id"] = get(item, "tool_call_id")
    return out


def completion_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = kwargs.get("model", args[0] if args else None)
    messages = kwargs.get("messages", args[1] if len(args) > 1 else None) or []
    params = {k: to_jsonable(v) for k, v in given(kwargs, *PARAMS).items()}
    tools = kwargs.get("tools")
    return {
        "name": "completion %s" % model if model else "completion",
        "input": [_message(m) for m in messages],
        "model": {"provider": _provider(model, kwargs), "name": model, "parameters": params or None},
        "attributes": {"tools": to_jsonable(tools)} if tools else None,
        "stream": bool(kwargs.get("stream")),
    }


def _hidden(result: Any) -> Dict[str, Any]:
    hidden = getattr(result, "_hidden_params", None)
    return hidden if isinstance(hidden, dict) else {}


def set_usage(span: Span, usage: Any, cost: Any = None) -> None:
    if usage is None and cost is None:
        return
    span.set_usage(
        input_tokens=get(usage, "prompt_tokens"),
        output_tokens=get(usage, "completion_tokens"),
        cached_input_tokens=get(usage, "prompt_tokens_details", "cached_tokens"),
        reasoning_tokens=get(usage, "completion_tokens_details", "reasoning_tokens"),
        cost_usd=cost if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None,
    )


def completion_response(span: Span, result: Any) -> None:
    choices = get(result, "choices") or []
    if choices:
        out = _message(get(choices[0], "message") or {})
        out["role"] = "assistant"
        span.set_output(out)
        if get(choices[0], "finish_reason"):
            span.set_attribute("finish_reason", str(get(choices[0], "finish_reason")))
    hidden = _hidden(result)
    span.set_model(name=get(result, "model"), provider=hidden.get("custom_llm_provider"))
    set_usage(span, get(result, "usage"), hidden.get("response_cost"))


class CompletionAccumulator:
    def __init__(self) -> None:
        self.texts: List[str] = []
        self.calls: Dict[int, Dict[str, Any]] = {}
        self.usage: Any = None
        self.model: Optional[str] = None
        self.provider: Optional[str] = None
        self.finish: Optional[str] = None

    def add(self, chunk: Any) -> None:
        for choice in get(chunk, "choices") or []:
            delta = get(choice, "delta")
            content = get(delta, "content")
            if isinstance(content, str):
                self.texts.append(content)
            for index, call in enumerate(get(delta, "tool_calls") or []):
                slot = self.calls.setdefault(get(call, "index", default=index), {"id": None, "name": None, "arguments": ""})
                slot["id"] = get(call, "id") or slot["id"]
                slot["name"] = get(call, "function", "name") or slot["name"]
                if isinstance(get(call, "function", "arguments"), str):
                    slot["arguments"] += get(call, "function", "arguments")
            if get(choice, "finish_reason"):
                self.finish = str(get(choice, "finish_reason"))
        if get(chunk, "usage") is not None:
            self.usage = get(chunk, "usage")
        if get(chunk, "model"):
            self.model = get(chunk, "model")
        self.provider = _hidden(chunk).get("custom_llm_provider") or self.provider

    def apply(self, span: Span) -> None:
        out: Dict[str, Any] = {"role": "assistant", "content": "".join(self.texts)}
        if self.calls:
            out["tool_calls"] = [c for _, c in sorted(self.calls.items())]
        span.set_output(out)
        span.set_model(name=self.model, provider=self.provider)
        if self.finish:
            span.set_attribute("finish_reason", self.finish)
        set_usage(span, self.usage)


def embedding_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = kwargs.get("model", args[0] if args else None)
    return {
        "name": "embedding %s" % model if model else "embedding",
        "input": to_jsonable(kwargs.get("input", args[1] if len(args) > 1 else None)),
        "model": {"provider": _provider(model, kwargs), "name": model},
    }


def embedding_response(span: Span, result: Any) -> None:
    data = get(result, "data") or []
    first = get(data[0], "embedding") if data else None
    span.set_output({"count": len(data), "dimensions": len(first) if isinstance(first, list) else None})
    hidden = _hidden(result)
    if hidden.get("custom_llm_provider"):
        span.set_model(provider=hidden["custom_llm_provider"])
    set_usage(span, get(result, "usage"), hidden.get("response_cost"))


COMPLETION = Call(completion_request, completion_response, accumulator=CompletionAccumulator, bound=False)
EMBEDDING = Call(embedding_request, embedding_response, kind="embedding", bound=False)


def patch(module: ModuleType) -> None:
    for name in ("completion", "acompletion"):
        wrap(GROUP, module, name, call_wrapper(COMPLETION))
    for name in ("embedding", "aembedding"):
        wrap(GROUP, module, name, call_wrapper(EMBEDDING))


def unpatch() -> None:
    unwrap(GROUP)
