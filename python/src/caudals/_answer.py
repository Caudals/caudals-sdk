"""Reads what the function given to ``evaluate`` returned: its text or
messages, the tools it called, the passages it found and what it cost."""

from __future__ import annotations

import concurrent.futures
import decimal
import inspect
import math
import numbers
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from ._live import Collector, content_text, describe_error, get, is_async_iterator, is_http_response, is_iterator, parsed, response_text
from ._serialize import to_jsonable

ANSWER_FIELDS = frozenset(("text", "messages", "tool_calls", "context", "usage", "latency_ms"))
_USAGE = ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens", "cost_usd")
_TOOL_CALLS = '{"name", "arguments", "result"}'


class AnswerError(TypeError):
    """The function returned something of the wrong shape."""


@dataclass
class Answer:
    output: Dict[str, Any]
    raw: Any = None
    usage: Optional[Dict[str, float]] = None  # what the function says it used
    reported_usage: Optional[Dict[str, float]] = None  # what a library reports: it counts only when the trace saw no model call
    latency_ms: Optional[float] = None


def read_answer(raw: Any, normalize: Callable[[Any], Dict[str, Any]], role_of: Callable[[Any], Any]) -> Answer:
    """Raises AnswerError, which says what field is wrong."""
    calls = get(raw, "tool_calls")
    # {"text": ...} is an answer written for us, where a mistake has to be heard.
    # Anything else may use these names for something of its own.
    ours = isinstance(raw, dict) and "choices" not in raw and bool(raw) and (isinstance(raw.get("text"), str) or set(raw) <= ANSWER_FIELDS)
    if not ours:
        return _read_foreign(raw, calls, normalize, role_of)

    context, usage, latency = raw.get("context"), raw.get("usage"), raw.get("latency_ms")
    given = {k: v for k, v in raw.items() if k in ("text", "messages") and v is not None}
    rich = any(v is not None for v in (calls, context, usage, latency))
    if rich and "text" in given and not isinstance(given["text"], str):
        raise AnswerError("text is a string, not %s" % _said(given["text"]))
    answer = Answer(output={"text": ""} if rich and not given else normalize(given or raw), raw=raw)
    if calls is not None:
        answer.output["tool_calls"] = _public(read_calls(calls))
    else:
        _add_calls(answer.output, _calls_in_messages(raw.get("messages"), role_of))
    if context is not None:
        answer.output["context"] = read_context(context)
    if usage is not None:
        answer.usage = read_usage(usage)
    if latency is not None:
        answer.latency_ms = number(latency)
        if answer.latency_ms is None or answer.latency_ms < 0:
            raise AnswerError("latency_ms is a number of milliseconds, not %s" % _said(latency))
    return answer


def _read_foreign(raw: Any, calls: Any, normalize: Callable[[Any], Dict[str, Any]], role_of: Callable[[Any], Any]) -> Answer:
    """The result of a library, or a state with fields of its own: what can be
    read is read, and the rest is not a mistake."""
    if raw is None or isinstance(raw, (str, bytes, int, float)):
        return Answer(output=normalize(raw), raw=raw)
    choices = get(raw, "choices")
    message = get(choices[0], "message") if isinstance(choices, (list, tuple)) and choices else None
    found = _attempt(read_calls, get(message, "tool_calls") or calls or [])
    if not found:
        found = _calls_in_messages(raw if isinstance(raw, (list, tuple)) else get(raw, "messages"), role_of)
    only_calls = bool(found) and content_text(get(message if message is not None else raw, "content")) is None and message is not None
    output = {"text": ""} if only_calls else normalize(raw)
    _add_calls(output, found)
    context = _attempt(read_context, get(raw, "context")) if get(raw, "context") is not None else None
    if context is not None:
        output["context"] = context
    return Answer(output=output, raw=raw, reported_usage=_attempt(read_usage, get(raw, "usage")))


def _attempt(fn: Callable[[Any], Any], value: Any) -> Any:
    try:
        return fn(value)
    except Exception:
        return None


def _add_calls(output: Dict[str, Any], calls: Optional[List[Dict[str, Any]]]) -> None:
    # No calls in what a library returned does not mean that there were none: an agent of several steps returns its last one.
    if calls:
        output["tool_calls"] = _public(calls)


def _said(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, str):
        return repr(value[:40])
    if isinstance(value, (bool, int, float)):
        return repr(value)
    return "a %s" % type(value).__name__


def number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, decimal.Decimal)):
        return None
    if isinstance(value, int):
        return value
    out = float(value)
    return out if math.isfinite(out) else None


def read_calls(value: Any) -> List[Dict[str, Any]]:
    """Tool calls as Caudals writes them, or as OpenAI and LangChain do."""
    if not isinstance(value, (list, tuple)):
        raise AnswerError("tool_calls is a list of %s, not %s" % (_TOOL_CALLS, _said(value)))
    out = []
    for i, raw in enumerate(value):
        if raw is None or isinstance(raw, (str, bytes, int, float, list, tuple)):
            raise AnswerError("tool_calls[%d] is %s, not %s" % (i, _TOOL_CALLS, _said(raw)))
        function = get(raw, "function")
        source = raw if function is None or isinstance(function, str) else function
        name = get(source, "name")
        if not isinstance(name, str) or not name:
            raise AnswerError('tool_calls[%d] needs the name of the tool, such as {"name": "search", "arguments": {"query": "prices"}}' % i)
        call: Dict[str, Any] = {"name": name, "_id": get(raw, "id")}
        arguments = next((a for a in (get(source, key) for key in ("arguments", "args", "input")) if a is not None), None)
        result = next((r for r in (get(raw, key) for key in ("result", "output")) if r is not None), None)
        if arguments is not None:
            call["arguments"] = to_jsonable(parsed(arguments) if isinstance(arguments, str) else arguments)
        if result is not None:
            call["result"] = to_jsonable(result)
        out.append(call)
    return out


def _public(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The id of a call pairs it with its result, and is not sent."""
    return [{k: v for k, v in call.items() if k != "_id"} for call in calls]


def _calls_in_messages(messages: Any, role_of: Callable[[Any], Any]) -> List[Dict[str, Any]]:
    """The tools called since the user last wrote."""
    if not isinstance(messages, (list, tuple)):
        return []
    turn: List[Any] = []
    for message in messages:
        if role_of(message) == "user":
            turn = []
        else:
            turn.append(message)
    calls = [call for m in turn for call in (_attempt(read_calls, get(m, "tool_calls") or []) or [])]
    for message in turn:
        answered = get(message, "tool_call_id")
        for call in calls:
            if answered is not None and call["_id"] == answered and "result" not in call:
                call["result"] = to_jsonable(get(message, "content"))
                break
    return calls


def read_context(value: Any) -> List[str]:
    passages = [value] if isinstance(value, str) else value
    if not isinstance(passages, (list, tuple)):
        raise AnswerError("context is a list with the text of each passage, not %s" % _said(value))
    out = []
    for i, passage in enumerate(passages):
        text = passage if isinstance(passage, str) else next((t for t in (get(passage, k) for k in ("page_content", "content", "text")) if isinstance(t, str)), None)
        if text is None:
            raise AnswerError("context[%d] is the text of a passage, not %s" % (i, _said(passage)))
        out.append(text)
    return out


def read_usage(value: Any) -> Optional[Dict[str, float]]:
    if value is None or isinstance(value, (str, int, float, list, tuple)):
        raise AnswerError('usage is {"input_tokens", "output_tokens", "cost_usd"}, not %s' % _said(value))
    for key in ("input_tokens", "output_tokens", "cost_usd"):
        given = get(value, key)
        if given is not None and (number(given) is None or number(given) < 0):  # type: ignore[operator]
            raise AnswerError("usage.%s is a number, not %s" % (key, _said(given)))
    out = {key: number(get(value, key)) for key in _USAGE}
    if out["input_tokens"] is None:
        out["input_tokens"] = number(get(value, "prompt_tokens"))
    if out["output_tokens"] is None:
        out["output_tokens"] = number(get(value, "completion_tokens"))
    return {k: v for k, v in out.items() if v is not None} or None


def add_up(all_usage: Sequence[Optional[Dict[str, float]]]) -> Optional[Dict[str, float]]:
    total: Dict[str, float] = {}
    for usage in all_usage:
        for key, value in (usage or {}).items():
            total[key] = total.get(key, 0) + value
    return total or None


# ---------------------------------------------------------------------------
# Streams and responses: here nobody else is going to read them
# ---------------------------------------------------------------------------


def _read_response(response: Any) -> Any:
    text = response_text(response)
    if text is None and isinstance(get(response, "text"), str):
        text = response.text
    if response.status_code >= 400:
        raise RuntimeError(describe_error(response.status_code, text))
    return response if text is None else parsed(text)


def read_live(value: Any) -> Any:
    """Reads a generator, a stream or a response to its end. What has to be
    awaited comes back as it is."""
    if is_http_response(value):
        body = get(value, "body_iterator")  # StreamingResponse of Starlette
        if body is None or value.status_code >= 400:
            return _read_response(value)
        value = body
    if isinstance(value, concurrent.futures.Future):
        return read_live(value.result())
    if not is_iterator(value):
        return value
    collector = Collector()
    for chunk in value:
        collector.add(chunk)
    return collector.output()


def needs_loop(value: Any) -> bool:
    return inspect.isawaitable(value) or is_async_iterator(value)


async def read_async(value: Any) -> Any:
    """Awaits, and reads a stream to its end."""
    if inspect.isawaitable(value):
        value = await value
    if is_http_response(value) and is_async_iterator(get(value, "body_iterator")) and value.status_code < 400:
        value = value.body_iterator
    if is_async_iterator(value) and not is_iterator(value):
        collector = Collector()
        async for chunk in value:
            collector.add(chunk)
        return collector.output()
    return value
