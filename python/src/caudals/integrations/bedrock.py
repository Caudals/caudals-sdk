"""Amazon Bedrock through boto3: every ``bedrock-runtime`` client gets
``converse``, ``converse_stream``, ``invoke_model`` and
``invoke_model_with_response_stream`` traced. Clients are patched as botocore
creates them, so create them after ``caudals.init()``."""

from __future__ import annotations

import io
import json
from types import ModuleType
from typing import Any, Dict, List, Optional

from .._log import logger
from .._serialize import to_jsonable
from .._tracing import Span
from ._patch import Call, call_wrapper, get, unwrap, wrap

GROUP = "bedrock"
WATCH = ("botocore",)
_METHODS = ("converse", "converse_stream", "invoke_model", "invoke_model_with_response_stream")


def _model_name(model_id: Any) -> Optional[str]:
    if not model_id:
        return None
    text = str(model_id)
    return text.rsplit("/", 1)[-1] if text.startswith("arn:") else text


def _blocks_text(blocks: Any) -> Any:
    if not isinstance(blocks, list):
        return to_jsonable(blocks)
    texts = [b.get("text") for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str)]
    if texts and len(texts) == len(blocks):
        return "".join(texts)
    return to_jsonable(blocks)


def _converse_message(message: Any) -> Dict[str, Any]:
    content = get(message, "content") or []
    out: Dict[str, Any] = {"role": get(message, "role") or "user", "content": _blocks_text(content)}
    calls = [b["toolUse"] for b in content if isinstance(b, dict) and "toolUse" in b]
    if calls:
        out["tool_calls"] = [{"id": c.get("toolUseId"), "name": c.get("name"), "arguments": to_jsonable(c.get("input"))} for c in calls]
        texts = [b.get("text") for b in content if isinstance(b, dict) and isinstance(b.get("text"), str)]
        out["content"] = "".join(texts)
    return out


def _set_converse_usage(span: Span, usage: Any) -> None:
    if not usage:
        return
    read = get(usage, "cacheReadInputTokens") or 0
    write = get(usage, "cacheWriteInputTokens") or 0
    base = get(usage, "inputTokens")
    span.set_usage(
        input_tokens=(base or 0) + read + write if base is not None else None,
        output_tokens=get(usage, "outputTokens"),
        cached_input_tokens=read or None,
    )


def converse_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model_id = kwargs.get("modelId")
    messages: List[Dict[str, Any]] = []
    system = kwargs.get("system")
    if system:
        messages.append({"role": "system", "content": _blocks_text(system)})
    messages.extend(_converse_message(m) for m in kwargs.get("messages") or [])
    config = kwargs.get("inferenceConfig") or {}
    name = _model_name(model_id)
    tools = get(kwargs.get("toolConfig"), "tools")
    return {
        "name": "converse %s" % name if name else "converse",
        "input": messages,
        "model": {"provider": "bedrock", "name": name, "parameters": to_jsonable(config) or None},
        "attributes": {"tools": to_jsonable(tools)} if tools else None,
        "stream": False,
    }


def converse_stream_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    req = converse_request(instance, args, kwargs)
    req["stream"] = True
    return req


def converse_response(span: Span, result: Any) -> None:
    message = get(result, "output", "message")
    if message is not None:
        span.set_output(_converse_message(message))
    if get(result, "stopReason"):
        span.set_attribute("finish_reason", get(result, "stopReason"))
    _set_converse_usage(span, get(result, "usage"))


class ConverseStreamAccumulator:
    def __init__(self) -> None:
        self.texts: List[str] = []
        self.calls: List[Dict[str, Any]] = []
        self.usage: Any = None
        self.stop: Optional[str] = None

    def add(self, event: Any) -> None:
        if not isinstance(event, dict):
            return
        if "contentBlockStart" in event:
            tool = get(event, "contentBlockStart", "start", "toolUse")
            if tool:
                self.calls.append({"id": tool.get("toolUseId"), "name": tool.get("name"), "arguments": ""})
        elif "contentBlockDelta" in event:
            delta = get(event, "contentBlockDelta", "delta") or {}
            if isinstance(delta.get("text"), str):
                self.texts.append(delta["text"])
            elif isinstance(get(delta, "toolUse", "input"), str) and self.calls:
                self.calls[-1]["arguments"] += delta["toolUse"]["input"]
        elif "messageStop" in event:
            self.stop = get(event, "messageStop", "stopReason")
        elif "metadata" in event:
            self.usage = get(event, "metadata", "usage")

    def apply(self, span: Span) -> None:
        out: Dict[str, Any] = {"role": "assistant", "content": "".join(self.texts)}
        if self.calls:
            for call in self.calls:
                try:
                    call["arguments"] = json.loads(call["arguments"]) if call["arguments"] else {}
                except ValueError:
                    pass
            out["tool_calls"] = self.calls
        span.set_output(out)
        if self.stop:
            span.set_attribute("finish_reason", self.stop)
        _set_converse_usage(span, self.usage)


# -- invoke_model: provider-specific JSON bodies -------------------------------


def _json_body(body: Any) -> Any:
    try:
        if hasattr(body, "read"):
            return None  # a file: leave it unread
        if isinstance(body, (bytes, bytearray)):
            body = body.decode("utf-8")
        return json.loads(body) if isinstance(body, str) else body
    except Exception:
        return None


def _invoke_input(body: Any) -> Any:
    if not isinstance(body, dict):
        return body
    messages: List[Dict[str, Any]] = []
    system = body.get("system")
    if system:
        messages.append({"role": "system", "content": _blocks_text(system) if isinstance(system, list) else system})
    for item in body.get("messages") or []:
        if isinstance(item, dict):
            content = item.get("content")
            messages.append({"role": item.get("role", "user"), "content": _blocks_text(content) if isinstance(content, list) else content})
    if messages:
        return messages
    for key in ("prompt", "inputText", "message", "texts", "inputs", "input"):
        if key in body:
            return body[key]
    return body


def _invoke_params(body: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(body, dict):
        return None
    keys = ("max_tokens", "temperature", "top_p", "top_k", "max_gen_len", "stop_sequences")
    params = {k: body[k] for k in keys if k in body}
    params.update(body.get("inferenceConfig") or {})
    params.update(body.get("textGenerationConfig") or {})
    return params or None


def invoke_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    model_id = kwargs.get("modelId")
    name = _model_name(model_id)
    body = _json_body(kwargs.get("body"))
    embedding = "embed" in str(model_id or "").lower()
    return {
        "name": "invoke_model %s" % name if name else "invoke_model",
        "kind": "embedding" if embedding else "llm",
        "input": _invoke_input(body),
        "model": {"provider": "bedrock", "name": name, "parameters": _invoke_params(body)},
        "stream": False,
    }


def invoke_stream_request(instance: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    req = invoke_request(instance, args, kwargs)
    req["stream"] = True
    return req


def _invoke_output(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    if isinstance(data.get("content"), list):  # Anthropic
        return {"role": "assistant", "content": _blocks_text([b for b in data["content"] if b.get("type") == "text"] or data["content"])}
    if get(data, "output", "message") is not None:  # Nova
        return _converse_message(data["output"]["message"])
    for path in (("generation",), ("results", 0, "outputText"), ("outputs", 0, "text"), ("text",), ("completion",), ("choices", 0, "message", "content")):
        value: Any = data
        for key in path:
            if isinstance(key, int):
                value = value[key] if isinstance(value, list) and len(value) > key else None
            else:
                value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, str):
            return {"role": "assistant", "content": value}
    if "embedding" in data or "embeddings" in data:
        vectors = data.get("embeddings") or [data.get("embedding")]
        return {"count": len(vectors) if isinstance(vectors, list) else None}
    return data


def _invoke_usage(span: Span, data: Any, headers: Dict[str, Any]) -> None:
    usage = get(data, "usage") or {}
    input_tokens = get(usage, "input_tokens") or get(usage, "inputTokens") or get(data, "prompt_token_count") or get(data, "inputTextTokenCount")
    output_tokens = get(usage, "output_tokens") or get(usage, "outputTokens") or get(data, "generation_token_count")
    cache_read = get(usage, "cache_read_input_tokens") or get(usage, "cacheReadInputTokenCount") or 0
    cache_write = get(usage, "cache_creation_input_tokens") or 0
    if input_tokens is None and headers.get("x-amzn-bedrock-input-token-count"):
        input_tokens = int(headers["x-amzn-bedrock-input-token-count"])
    if output_tokens is None and headers.get("x-amzn-bedrock-output-token-count"):
        output_tokens = int(headers["x-amzn-bedrock-output-token-count"])
    if input_tokens is not None:
        input_tokens += cache_read + cache_write
    span.set_usage(input_tokens=input_tokens, output_tokens=output_tokens, cached_input_tokens=cache_read or None)


def invoke_response(span: Span, result: Any) -> None:
    headers = get(result, "ResponseMetadata", "HTTPHeaders") or {}
    body = result.get("body") if isinstance(result, dict) else None
    data = None
    if body is not None and hasattr(body, "read"):
        raw = body.read()
        try:
            from botocore.response import StreamingBody  # type: ignore[import-not-found]

            result["body"] = StreamingBody(io.BytesIO(raw), len(raw))
        except Exception:
            result["body"] = io.BytesIO(raw)
        data = _json_body(raw)
    span.set_output(_invoke_output(data))
    _invoke_usage(span, data, headers)


class InvokeStreamAccumulator:
    def __init__(self) -> None:
        self.texts: List[str] = []
        self.usage: Dict[str, Any] = {}

    def add(self, event: Any) -> None:
        raw = get(event, "chunk", "bytes")
        if raw is None:
            return
        data = _json_body(raw)
        if not isinstance(data, dict):
            return
        text = (
            get(data, "delta", "text")
            or get(data, "generation")
            or get(data, "outputText")
            or get(data, "contentBlockDelta", "delta", "text")
        )
        if isinstance(text, str):
            self.texts.append(text)
        metrics = data.get("amazon-bedrock-invocationMetrics")
        if isinstance(metrics, dict):
            self.usage = {"input_tokens": metrics.get("inputTokenCount"), "output_tokens": metrics.get("outputTokenCount")}

    def apply(self, span: Span) -> None:
        span.set_output({"role": "assistant", "content": "".join(self.texts)})
        if self.usage:
            span.set_usage(**self.usage)


def _no_response(span: Span, result: Any) -> None:
    pass


CONVERSE = Call(converse_request, converse_response, accumulator=ConverseStreamAccumulator, bound=False)
CONVERSE_STREAM = Call(converse_stream_request, _no_response, accumulator=ConverseStreamAccumulator, bound=False, stream_key="stream")
INVOKE = Call(invoke_request, invoke_response, bound=False)
INVOKE_STREAM = Call(invoke_stream_request, _no_response, accumulator=InvokeStreamAccumulator, bound=False, stream_key="body")
_CALLS = {
    "converse": CONVERSE,
    "converse_stream": CONVERSE_STREAM,
    "invoke_model": INVOKE,
    "invoke_model_with_response_stream": INVOKE_STREAM,
}


def instrument_client(client: Any) -> Any:
    """Trace one boto3 ``bedrock-runtime`` client (done for you on creation)."""
    try:
        if client.meta.service_model.service_name != "bedrock-runtime":
            return client
    except Exception:
        return client
    for name, call in _CALLS.items():
        method = getattr(client, name, None)
        if method is None or getattr(method, "__caudals_original__", None) is not None:
            continue
        try:
            wrapper = call_wrapper(call)(method)
            wrapper.__caudals_original__ = method  # type: ignore[attr-defined]
            setattr(client, name, wrapper)
        except Exception as exc:
            logger.debug("Caudals: could not patch bedrock %s: %s", name, exc)
    return client


def _create_client_factory(original: Any) -> Any:
    def create_client(self: Any, *args: Any, **kwargs: Any) -> Any:
        client = original(self, *args, **kwargs)
        try:
            instrument_client(client)
        except Exception:
            pass
        return client

    return create_client


def patch(module: ModuleType) -> None:
    import importlib

    try:
        client_module = importlib.import_module("botocore.client")
    except Exception:
        return
    creator = getattr(client_module, "ClientCreator", None)
    if creator is not None:
        wrap(GROUP, creator, "create_client", _create_client_factory)


def unpatch() -> None:
    unwrap(GROUP)
