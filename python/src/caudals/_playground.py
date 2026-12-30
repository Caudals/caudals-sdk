"""``@caudals.playground``: a function of yours that people run from the
playground of Caudals while ``caudals serve`` is running."""

from __future__ import annotations

import asyncio
import enum
import inspect
import threading
import time
import traceback
import types
import typing
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._client import CaudalsError
from ._answer import needs_loop, read_async, read_live
from ._evaluate import _usage, last_user_text, normalize_output, output_text
from ._log import logger
from ._serialize import to_jsonable
from ._tracing import Trace, activate, deactivate

LONGEST_S = 600


class PlaygroundError(CaudalsError):
    """A function that the playground cannot run as it is written."""


class Program:
    """A function with what the playground can change of it."""

    def __init__(self, fn: Callable[..., Any], name: str, timeout: Optional[float]) -> None:
        self.fn = fn
        self.name = name
        self.timeout = timeout
        self.description = (inspect.getdoc(fn) or "").strip().split("\n")[0][:500]
        self.wants_messages, self.wants_conversation, self.parameters = _read(fn, name)
        self._types = {p["name"]: p.pop("_as") for p in self.parameters}

    def offer(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"name": self.name, "parameters": self.parameters}
        if self.description:
            out["description"] = self.description
        if self.timeout:
            out["timeout_s"] = int(self.timeout)
        return out

    def arguments(self, call: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        messages = call.get("messages") or []
        question = messages if self.wants_messages else last_user_text(messages)
        extra = {k: self._types[k](v) for k, v in (call.get("parameters") or {}).items() if k in self._types}
        if self.wants_conversation:
            extra["conversation"] = call.get("conversation")
        return question, extra

    def run(self, call: Dict[str, Any], agent: Optional[str] = None) -> Dict[str, Any]:
        """Answers one question. An error of the function is part of the answer."""
        question, extra = self.arguments(call)
        trace = Trace(
            name=self.name,
            agent=agent,
            environment="development",
            session_id=call.get("conversation"),
            metadata={"caudals_program": self.name, **({"parameters": call["parameters"]} if call.get("parameters") else {})},
            tags=["playground"],
            input=question,
        )
        started = time.perf_counter()
        try:
            raw = self._call(trace, question, extra)
            answer = _answer(raw)
        except (Exception, SystemExit) as exc:
            logger.debug("%s failed", self.name, exc_info=True)
            answer = {"error": describe(exc)}
            trace.set_error({"type": type(exc).__name__, "message": str(exc) or type(exc).__name__})
        answer["ms"] = min(round((time.perf_counter() - started) * 1000, 1), LONGEST_S * 1000)
        trace.end(output=answer.get("text"))
        usage = _usage(trace.usage)
        if usage and "error" not in answer:
            answer["usage"] = {k: v for k, v in usage.items() if k in ("input_tokens", "output_tokens", "cost_usd")}
        return answer

    def _call(self, trace: Trace, question: Any, extra: Dict[str, Any]) -> Any:
        def here(make: Callable[[], Any]) -> Any:
            token = activate(trace)
            try:
                return read_live(make())
            finally:
                deactivate(token)

        async def there(make: Callable[[], Any]) -> Any:
            token = activate(trace)
            try:
                return await read_async(make())
            finally:
                deactivate(token)

        def ask() -> Any:
            return self.fn(question, **extra)

        if inspect.iscoroutinefunction(self.fn):
            value = asyncio.run_coroutine_threadsafe(there(ask), _loop()).result()
            return here(lambda: value)
        value = here(ask)
        if not needs_loop(value):
            return value
        waiting = value
        value = asyncio.run_coroutine_threadsafe(there(lambda: waiting), _loop()).result()
        return here(lambda: value)


_programs: Dict[str, Program] = {}


def programs() -> List[Program]:
    return list(_programs.values())


def playground(name: Any = None, *, timeout: Optional[float] = None) -> Any:
    """Offers a function to the playground of Caudals, where people ask it
    questions and change its parameters. Leave ``caudals serve`` running with
    its file.

    ::

        @caudals.playground
        def booking_flow(question: str, retries: bool = True, tone: Literal["short", "warm"] = "short"):
            return agent.run(question, retries=retries, tone=tone)

    The first argument is what the person wrote, or the whole conversation when
    it is called ``messages``. An argument called ``conversation`` gets an id
    that is the same in every message of a conversation. ``timeout`` is how
    many seconds an answer may take: 120, or up to 600.
    """
    if timeout is not None and not 5 <= timeout <= LONGEST_S:
        raise ValueError("timeout goes from 5 to %d seconds" % LONGEST_S)

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        label = name if isinstance(name, str) else getattr(fn, "__name__", "program")
        _programs[label] = Program(fn, label, timeout)
        return fn

    return decorate(name) if callable(name) else decorate


# ---------------------------------------------------------------------------
# Reading a function
# ---------------------------------------------------------------------------


def _read(fn: Callable[..., Any], name: str) -> Tuple[bool, bool, List[Dict[str, Any]]]:
    signature = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # a hint that only exists for the type checker
        hints = {}
    named = [p for p in signature.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    if not named or named[0].kind is named[0].KEYWORD_ONLY:
        raise PlaygroundError("%s needs a first argument for the question" % name)
    parameters = []
    conversation = False
    for p in named[1:]:
        if p.name == "conversation":
            conversation = True
            continue
        found = None if p.kind is p.POSITIONAL_ONLY else _parameter(p, hints.get(p.name))
        if found:
            parameters.append(found)
        elif p.default is p.empty:
            raise PlaygroundError("%s: the playground cannot fill in %s. Give it a default, or a type it can show: bool, int, float, str or Literal" % (name, p.name))
    return named[0].name == "messages", conversation, parameters


def _parameter(p: inspect.Parameter, hint: Any) -> Optional[Dict[str, Any]]:
    default = None if p.default is p.empty else p.default
    if typing.get_origin(hint) in (typing.Union, getattr(types, "UnionType", None)) and hint is not None:  # Optional[str], str | None
        rest = [a for a in typing.get_args(hint) if a is not type(None)]
        hint = rest[0] if len(rest) == 1 else None
    if hint is None and default is not None:
        hint = type(default)
    out: Dict[str, Any] = {"name": p.name}
    if typing.get_origin(hint) is typing.Literal and all(isinstance(a, str) for a in typing.get_args(hint)):
        out.update(type="choice", choices=list(typing.get_args(hint)), _as=str)
    elif inspect.isclass(hint) and issubclass(hint, enum.Enum) and all(isinstance(m.value, str) for m in hint):
        out.update(type="choice", choices=[m.value for m in hint], _as=hint)
    elif hint is bool:
        out.update(type="yes_no", _as=bool)
    elif hint is int or hint is float:
        out.update(type="number", _as=hint)
    elif hint is str:
        out.update(type="text", _as=str)
    else:
        return None
    if default is not None:
        out["default"] = default.value if isinstance(default, enum.Enum) else default
    return out


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


def _answer(raw: Any) -> Dict[str, Any]:
    answer: Dict[str, Any] = {"text": output_text(normalize_output(raw))[:200_000]}
    if isinstance(raw, dict):
        context = raw.get("context")
        if isinstance(context, (list, tuple)):
            answer["context"] = [c if isinstance(c, str) else str(to_jsonable(c)) for c in context][:100]
        calls = raw.get("tool_calls")
        if isinstance(calls, (list, tuple)):
            answer["tool_calls"] = [c for c in to_jsonable(list(calls)) if isinstance(c, dict) and isinstance(c.get("name"), str)][:200]
    return answer


def describe(exc: BaseException) -> str:
    """``SlotConflict in reserve(): that slot is taken``."""
    frames = traceback.extract_tb(exc.__traceback__)
    where = " in %s()" % frames[-1].name if frames and frames[-1].name != "<module>" else ""
    text = str(exc).strip()
    return ("%s%s%s" % (type(exc).__name__, where, ": " + text if text else ""))[:4000]


# Coroutines of every call share one loop, so a client they share stays good.
_running: Optional[asyncio.AbstractEventLoop] = None
_lock = threading.Lock()


def _loop() -> asyncio.AbstractEventLoop:
    global _running
    with _lock:
        if _running is None:
            _running = asyncio.new_event_loop()
            threading.Thread(target=_running.run_forever, name="caudals-serve", daemon=True).start()
        return _running
