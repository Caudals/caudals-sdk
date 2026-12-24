"""Google GenAI (``google-genai``, Gemini API and Vertex AI): generate_content,
generate_content_stream and embed_content, sync and async."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Dict, List, Optional

from .._serialize import is_given, to_jsonable
from .._tracing import Span
from ._patch import Call, call_wrapper, get, unwrap, wrap

GROUP = "google_genai"
WATCH = ("google.genai",)

PARAMS = (
    "temperature",
    "top_p",
    "top_k",
    "max_output_tokens",
    "candidate_count",
    "stop_sequences",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "response_mime_type",
    "thinking_config",
)


def _provider(instance: Any) -> str:
    client = getattr(instance, "_api_client", None)
    return "vertex" if getattr(client, "vertexai", False) else "google"


def _content(item: Any) -> Dict[str, Any]:
    if isinstance(item, str):
        return {"role": "user", "content": item}
    role = get(item, "role") or "user"
    parts = get(item, "parts")
    if parts is None:
        text = get(item, "text")
        return {"role": "user", "content": text if text is not None else to_jsonable(item)}
    texts: List[str] = []
    calls = []
    others = []
    for part in parts or []:
        if isinstance(part, str):
            texts.append(part)
        elif get(part, "thought"):
            continue  # thought summaries are not the answer
        elif get(part, "text") is not None:
            texts.append(get(part, "text"))
        elif get(part, "function_call") is not None:
            call = get(part, "function_call")
            calls.append({"id": get(call, "id"), "name": get(call, "name"), "arguments": to_jsonable(get(call, "args"))})
        elif get(part, "function_response") is not None:
            others.append({"function_response": to_jsonable(get(part, "function_response"))})
        else:
            others.append(to_jsonable(part))
    message: Dict[str, Any] = {"role": "assistant" if role == "model" else role}
    message["content"] = "".join(texts) if texts and not others else ([*texts, *others] if others else "")
    if calls:
        message["tool_calls"] = calls
    return message


def contents_messages(contents: Any, system: Any = None) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if system is not None:
        sys_message = _content(system)
        messages.append({"role": "system", "content": sys_message.get("content")})
    if contents is None:
        return messages
    if isinstance(contents, (str, dict)) or not isinstance(contents, (list, tuple)):
        contents = [contents]
    # a list of plain parts is one user message
    if contents and all(isinstance(c, str) or (get(c, "role") is None and get(c, "parts") is None) for c in contents):
        texts = [c if isinstance(c, str) else get(c, "text") for c in contents]
        if all(isinstance(t, str) for t in texts):
            messages.append({"role": "user", "content": "\n".join(texts)})
            return messages
    messages.extend(_content(c) for c in contents)
    return messages


def generate_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = kwargs.get("model", args[0] if args else None)
    contents = kwargs.get("contents", args[1] if len(args) > 1 else None)
    config = kwargs.get("config", args[2] if len(args) > 2 else None)
    params = {}
    for name in PARAMS:
        value = get(config, name)
        if value is not None and is_given(value):
            params[name] = to_jsonable(value)
    tools = get(config, "tools")
    name = str(model or "")
    if name.startswith("models/"):
        name = name[len("models/") :]
    return {
        "name": "generate_content %s" % name if name else "generate_content",
        "input": contents_messages(contents, get(config, "system_instruction")),
        "model": {"provider": _provider(instance), "name": name or None, "parameters": params or None},
        "attributes": {"tools": [to_jsonable(t) for t in tools]} if tools else None,
        "stream": False,
    }


def stream_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    req = generate_request(instance, args, kwargs)
    req["stream"] = True
    return req


def set_usage(span: Span, metadata: Any) -> None:
    if metadata is None:
        return
    prompt = get(metadata, "prompt_token_count")
    candidates = get(metadata, "candidates_token_count") or 0
    thoughts = get(metadata, "thoughts_token_count") or 0
    tool_prompt = get(metadata, "tool_use_prompt_token_count") or 0
    span.set_usage(
        input_tokens=(prompt or 0) + tool_prompt if prompt is not None else None,
        output_tokens=candidates + thoughts if (candidates or thoughts) else None,
        cached_input_tokens=get(metadata, "cached_content_token_count"),
        reasoning_tokens=thoughts or None,
    )


def generate_response(span: Span, result: Any) -> None:
    candidates = get(result, "candidates") or []
    if candidates:
        message = _content(get(candidates[0], "content") or {"role": "model", "parts": []})
        message["role"] = "assistant"
        finish = get(candidates[0], "finish_reason")
        if finish is not None:
            span.set_attribute("finish_reason", str(getattr(finish, "value", finish)))
        span.set_output(message)
    if get(result, "model_version"):
        span.set_model(name=get(result, "model_version"))
    set_usage(span, get(result, "usage_metadata"))


class GenerateAccumulator:
    def __init__(self) -> None:
        self.texts: List[str] = []
        self.calls: List[Dict[str, Any]] = []
        self.usage: Any = None
        self.model: Optional[str] = None
        self.finish: Optional[str] = None

    def add(self, chunk: Any) -> None:
        for candidate in get(chunk, "candidates") or []:
            for part in get(candidate, "content", "parts") or []:
                text = get(part, "text")
                if isinstance(text, str) and not get(part, "thought"):
                    self.texts.append(text)
                call = get(part, "function_call")
                if call is not None:
                    self.calls.append({"id": get(call, "id"), "name": get(call, "name"), "arguments": to_jsonable(get(call, "args"))})
            if get(candidate, "finish_reason") is not None:
                finish = get(candidate, "finish_reason")
                self.finish = str(getattr(finish, "value", finish))
        if get(chunk, "usage_metadata") is not None:
            self.usage = get(chunk, "usage_metadata")
        if get(chunk, "model_version"):
            self.model = get(chunk, "model_version")

    def apply(self, span: Span) -> None:
        message: Dict[str, Any] = {"role": "assistant", "content": "".join(self.texts)}
        if self.calls:
            message["tool_calls"] = self.calls
        span.set_output(message)
        if self.model:
            span.set_model(name=self.model)
        if self.finish:
            span.set_attribute("finish_reason", self.finish)
        set_usage(span, self.usage)


def embed_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model = str(kwargs.get("model", args[0] if args else "") or "")
    contents = kwargs.get("contents", args[1] if len(args) > 1 else None)
    return {
        "name": "embed_content %s" % model if model else "embed_content",
        "input": to_jsonable(contents),
        "model": {"provider": _provider(instance), "name": model or None},
    }


def embed_response(span: Span, result: Any) -> None:
    embeddings = get(result, "embeddings") or []
    first = get(embeddings[0], "values") if embeddings else None
    span.set_output({"count": len(embeddings), "dimensions": len(first) if isinstance(first, list) else None})


GENERATE = Call(generate_request, generate_response, accumulator=GenerateAccumulator)
STREAM = Call(stream_request, generate_response, accumulator=GenerateAccumulator)
EMBED = Call(embed_request, embed_response, kind="embedding")


def patch(module: ModuleType) -> None:
    import importlib

    try:
        models = importlib.import_module("google.genai.models")
    except Exception:
        return
    for cls_name in ("Models", "AsyncModels"):
        cls = getattr(models, cls_name, None)
        if cls is None:
            continue
        wrap(GROUP, cls, "generate_content", call_wrapper(GENERATE))
        wrap(GROUP, cls, "generate_content_stream", call_wrapper(STREAM))
        wrap(GROUP, cls, "embed_content", call_wrapper(EMBED))


def unpatch() -> None:
    unwrap(GROUP)
