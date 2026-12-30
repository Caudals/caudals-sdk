"""Tells streams, generators and HTTP messages from data, and puts together
what a stream says as its chunks go by."""

from __future__ import annotations

import codecs
import collections.abc
import concurrent.futures
import dataclasses
import inspect
import json
from typing import Any, Dict, List, Optional

# What a trace holds is cut to 256 KB; server-sent events carry more than their text.
MAX_TEXT = 1024 * 1024
MAX_ITEMS = 1000
_CLAUDE_EVENTS = ("message_start", "message_delta", "message_stop", "content_block_start", "content_block_delta", "content_block_stop", "ping")


def get(value: Any, name: str, default: Any = None) -> Any:
    """A field of a dict or of an object."""
    if isinstance(value, dict):
        return value.get(name, default)
    try:
        return getattr(value, name, default)
    except Exception:  # a property that raises, such as the text of a response that nobody read
        return default


def is_iterator(value: Any) -> bool:
    """A generator, a file or the stream of a library: what reading it uses up."""
    return hasattr(type(value), "__next__")


def is_async_iterator(value: Any) -> bool:
    kind = type(value)
    # A page of a list can be iterated too, but it is data.
    return hasattr(kind, "__anext__") or (hasattr(kind, "__aiter__") and not hasattr(value, "data"))


def _is_model(value: Any) -> bool:
    return isinstance(value, (dict, type, BaseException)) or dataclasses.is_dataclass(value) or hasattr(type(value), "model_dump")


def is_http_response(value: Any) -> bool:
    """A response of requests, httpx, Starlette, FastAPI, Flask or Django."""
    if _is_model(value):
        return False
    return isinstance(get(value, "status_code"), int) and get(value, "headers") is not None


def is_http_request(value: Any) -> bool:
    if _is_model(value):
        return False
    return isinstance(get(value, "method"), str) and get(value, "url") is not None and get(value, "headers") is not None


def is_live(value: Any) -> bool:
    return is_iterator(value) or is_async_iterator(value) or is_http_response(value) or inspect.isawaitable(value) or isinstance(value, concurrent.futures.Future)


def name_of_live(value: Any) -> Any:
    """What a live object is called where data was expected, or None when it is
    data. Its insides would fill the trace, and may hold credentials."""
    if is_http_request(value):
        return {"method": get(value, "method"), "url": str(get(value, "url"))}
    if is_http_response(value):
        return {"status": get(value, "status_code")}
    if is_iterator(value) or (is_async_iterator(value) and not isinstance(value, collections.abc.Mapping)):
        return "[stream]"
    return None


def parsed(text: str) -> Any:
    if text.lstrip()[:1] not in ("{", "["):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def response_text(response: Any) -> Optional[str]:
    """The body of a response that is already here, or None when it is still to be read."""
    try:
        if vars(response).get("_content") is False:  # requests, with stream=True
            return None
        if get(response, "is_streamed") or get(response, "streaming"):  # Flask, Django
            return None
        text = get(response, "text")
        if isinstance(text, str):
            return text
        for name in ("body", "data", "content"):
            body = get(response, name)
            if isinstance(body, (bytes, memoryview)):
                return bytes(body).decode("utf-8", errors="replace")
    except Exception:
        pass
    return None


class Collector:
    """The text of a stream, or its chunks when they are no text."""

    def __init__(self) -> None:
        self._parts: List[str] = []
        self._size = 0
        self._items: List[Any] = []
        self._count = 0
        self._bytes = 0
        self._decoder: Any = None
        self._binary = False
        self._other = False

    def add(self, chunk: Any) -> None:
        self._count += 1
        try:
            if isinstance(chunk, (bytes, bytearray)):
                self._decode(bytes(chunk))
                return
            text = _text_of_chunk(chunk)
        except Exception:
            text = None
        if text is None:
            self._other = True
        else:
            self._say(text)
        if len(self._items) < MAX_ITEMS:
            self._items.append(chunk)

    def output(self) -> Any:
        if self._binary:
            return "[%d bytes]" % self._bytes
        if self._count and not self._other:
            text = "".join(self._parts)
            if text or self._bytes or all(isinstance(i, str) for i in self._items):
                return text
        return self._items

    def _say(self, text: str) -> None:
        if self._size < MAX_TEXT:
            self._parts.append(text[: MAX_TEXT - self._size])
            self._size += len(self._parts[-1])

    def _decode(self, chunk: bytes) -> None:
        self._bytes += len(chunk)
        if self._binary:
            return
        if self._decoder is None:
            self._decoder = codecs.getincrementaldecoder("utf-8")()
        try:
            self._say(self._decoder.decode(chunk))
        except UnicodeDecodeError:
            self._binary = True


def content_text(content: Any) -> Optional[str]:
    """The text of a message, written as a string or as blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        texts = [b if isinstance(b, str) else get(b, "text") for b in content]
        found = [t for t in texts if isinstance(t, str)]
        if found:
            return "".join(found)
    return None


def _text_of_chunk(chunk: Any) -> Optional[str]:
    """The text a chunk adds, which may be none, or None when it is not a
    chunk of a model."""
    if isinstance(chunk, str):
        return chunk
    choices = get(chunk, "choices")
    if isinstance(choices, (list, tuple)):  # OpenAI chat
        first = choices[0] if choices else None
        return content_text(get(get(first, "delta"), "content")) or content_text(get(first, "text")) or ""
    kind = get(chunk, "type")
    if not isinstance(kind, str):
        return None
    if kind == "AIMessageChunk":  # LangChain
        return content_text(get(chunk, "content")) or ""
    if kind == "response.output_text.delta":  # OpenAI responses
        delta = get(chunk, "delta")
        return delta if isinstance(delta, str) else ""
    if kind.startswith("response."):
        return ""
    if kind in _CLAUDE_EVENTS:
        text = get(get(chunk, "delta"), "text")
        return text if isinstance(text, str) else ""
    return None


def output_of(value: Any) -> Any:
    """What a trace says of something live that nobody follows: the body of a
    response when it is there, or nothing."""
    if is_http_response(value):
        text = response_text(value)
        return parsed(text) if text else name_of_live(value)
    return None


def describe_error(status: int, text: Optional[str]) -> str:
    return "The agent answered %d%s" % (status, ": " + text[:500] if text else "")
