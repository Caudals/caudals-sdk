"""Helpers for integrations: reversible method patches, a generic wrapper for
provider calls, and stream proxies that end the span when a stream ends."""

from __future__ import annotations

import contextvars
import functools
import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

from .._log import logger
from .._sdk import get_sdk
from .._tracing import (
    UNSET,
    Span,
    activate,
    deactivate,
    get_current_span,
    start_span,
)

# (group, owner, attribute, original value in owner.__dict__ or None, had_own)
_patches: List[Tuple[str, Any, str, Any, bool]] = []


def is_patched(fn: Any) -> bool:
    return getattr(fn, "__caudals_original__", None) is not None


def wrap(group: str, owner: Any, attr: str, factory: Callable[[Callable], Callable]) -> bool:
    """Replace ``owner.attr`` with ``factory(original)``. Idempotent and
    reversible with :func:`unwrap`. Returns True when it patched."""
    try:
        current = getattr(owner, attr)
    except AttributeError:
        return False
    if is_patched(current) or not callable(current):
        return False
    own = getattr(owner, "__dict__", {})
    had_own = attr in own
    raw = own[attr] if had_own else None
    if isinstance(raw, (staticmethod, classmethod)):
        return False
    try:
        wrapper = factory(current)
        wrapper.__caudals_original__ = current  # type: ignore[attr-defined]
        setattr(owner, attr, wrapper)
    except Exception as exc:
        logger.debug("Caudals: could not patch %r.%s: %s", owner, attr, exc)
        return False
    _patches.append((group, owner, attr, raw, had_own))
    return True


def unwrap(group: Optional[str] = None) -> None:
    """Undo the patches of ``group`` (all when None)."""
    keep = []
    for entry in reversed(_patches):
        g, owner, attr, raw, had_own = entry
        if group is not None and g != group:
            keep.append(entry)
            continue
        try:
            if had_own:
                setattr(owner, attr, raw)
            else:
                delattr(owner, attr)
        except Exception:
            pass
    _patches[:] = list(reversed(keep))


def tracing_on() -> bool:
    try:
        return get_sdk().active
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Provider calls
# ---------------------------------------------------------------------------


class Call:
    """What a provider wrapper needs to know about one method.

    ``request(instance, args, kwargs)`` returns a dict with ``name``,
    ``input``, ``model``, ``attributes`` and ``stream``. ``response(span,
    result)`` fills the span from a result. ``accumulator()`` returns an object
    with ``add(chunk)`` and ``apply(span)`` for streams."""

    def __init__(
        self,
        request: Callable[[Any, tuple, dict], Dict[str, Any]],
        response: Callable[[Span, Any], None],
        *,
        kind: str = "llm",
        accumulator: Optional[Callable[[], Any]] = None,
        bound: bool = True,
        stream_key: Optional[str] = None,
    ) -> None:
        self.request = request
        self.response = response
        self.kind = kind
        self.accumulator = accumulator
        self.bound = bound
        # a stream returned inside a dict, such as Bedrock's {"stream": ...}
        self.stream_key = stream_key


class _Active:
    __slots__ = ("call", "req", "span", "token", "outer")

    def __init__(self, call: Call, req: Dict[str, Any], span: Optional[Span], token: Any, outer: Optional[Span]) -> None:
        self.call = call
        self.req = req
        self.span = span
        self.token = token
        self.outer = outer


def _same_kind_parent(kind: str) -> Optional[Span]:
    """The current span when a framework already opened one of this kind
    (an LLM or embedding call), so a provider call inside it does not open a
    second one."""
    if kind not in ("llm", "embedding"):
        return None
    current = get_current_span()
    if current is not None and current.kind == kind and not current.ended:
        return current
    return None


def _begin(call: Call, args: tuple, kwargs: dict) -> Optional[_Active]:
    if not tracing_on():
        return None
    try:
        if call.bound:
            instance, rest = (args[0] if args else None), args[1:]
        else:
            instance, rest = None, args
        req = call.request(instance, rest, kwargs) or {}
    except Exception as exc:
        logger.debug("Caudals: could not read a %s request: %s", call.kind, exc)
        return None
    kind = req.get("kind") or call.kind  # a request may decide its kind (Bedrock invoke_model)
    outer = _same_kind_parent(kind)
    if outer is not None:
        return _Active(call, req, None, None, outer)
    try:
        span = start_span(
            kind,
            req.get("name") or kind,
            input=req["input"] if "input" in req else UNSET,
            model=req.get("model"),
            attributes=req.get("attributes"),
        )
        token = activate(span.trace, span)
    except Exception as exc:
        logger.debug("Caudals: could not start a span: %s", exc)
        return None
    return _Active(call, req, span, token, None)


def _finish(active: _Active, result: Any, *, is_async: bool) -> Any:
    call, req, span = active.call, active.req, active.span
    if active.token is not None:
        deactivate(active.token)
    if active.outer is not None:  # enrich the framework's LLM span
        if req.get("stream"):
            return result
        try:
            scratch = Span(active.outer.trace, kind="llm", name="scratch")
            call.response(scratch, result)
            model = dict(req.get("model") or {})
            if scratch.model:
                model.update({k: v for k, v in scratch.model.items() if v})
            active.outer.enrich(model=model, usage=scratch.usage)
        except Exception as exc:
            logger.debug("Caudals: could not enrich the outer span: %s", exc)
        return result
    assert span is not None
    if req.get("stream") and call.accumulator is not None:
        try:
            acc = call.accumulator()
        except Exception:
            span.end()
            return result

        def on_done(error: Optional[BaseException]) -> None:
            try:
                acc.apply(span)
            except Exception as exc:
                logger.debug("Caudals: could not read a stream: %s", exc)
            span.end(error=error)

        try:
            if call.stream_key:
                try:
                    call.response(span, result)  # read what the container holds besides the stream
                except Exception:
                    pass
                inner = result[call.stream_key]
                proxy_cls = AsyncStreamProxy if is_async else StreamProxy
                result[call.stream_key] = proxy_cls(inner, acc.add, on_done)
                return result
            if is_async:
                return AsyncStreamProxy(result, acc.add, on_done)
            return StreamProxy(result, acc.add, on_done)
        except Exception:
            span.end()
            return result
    try:
        call.response(span, result)
    except Exception as exc:
        logger.debug("Caudals: could not read a %s response: %s", call.kind, exc)
    span.end()
    return result


def _fail(active: _Active, error: BaseException) -> None:
    if active.token is not None:
        deactivate(active.token)
    if active.span is not None:
        active.span.end(error=error)


def call_wrapper(call: Call) -> Callable[[Callable], Callable]:
    """A wrap() factory that traces a provider method, sync or async."""

    def factory(original: Callable) -> Callable:
        if inspect.isasyncgenfunction(original):
            # calling it returns an async generator at once: trace its iteration

            @functools.wraps(original)
            def agen_wrapper(*args: Any, **kwargs: Any) -> Any:
                active = _begin(call, args, kwargs)
                if active is None:
                    return original(*args, **kwargs)
                try:
                    result = original(*args, **kwargs)
                except BaseException as exc:
                    _fail(active, exc)
                    raise
                return _finish(active, result, is_async=True)

            return agen_wrapper

        if inspect.iscoroutinefunction(original):

            @functools.wraps(original)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                active = _begin(call, args, kwargs)
                if active is None:
                    return await original(*args, **kwargs)
                try:
                    result = await original(*args, **kwargs)
                except BaseException as exc:
                    _fail(active, exc)
                    raise
                return _finish(active, result, is_async=True)

            return async_wrapper

        @functools.wraps(original)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            active = _begin(call, args, kwargs)
            if active is None:
                return original(*args, **kwargs)
            try:
                result = original(*args, **kwargs)
            except BaseException as exc:
                _fail(active, exc)
                raise
            if inspect.iscoroutine(result):
                # A sync method that returns a coroutine: leave the context
                # as it was now, and finish when the coroutine completes.
                if active.token is not None:
                    deactivate(active.token)
                    active.token = None
                return _await_then_finish(active, result)
            return _finish(active, result, is_async=False)

        return sync_wrapper

    return factory


async def _await_then_finish(active: _Active, awaitable: Any) -> Any:
    # A sync method that returns an awaitable (some SDKs do this).
    try:
        result = await awaitable
    except BaseException as exc:
        _fail(active, exc)
        raise
    return _finish(active, result, is_async=True)


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------


class StreamProxy:
    """Iterates a provider stream, reporting each chunk, and ends the span when
    the stream is exhausted, fails or is closed. Everything else passes
    through to the wrapped stream."""

    def __init__(self, stream: Any, on_chunk: Callable[[Any], None], on_done: Callable[[Optional[BaseException]], None]) -> None:
        self.__dict__["_stream"] = stream
        self.__dict__["_iter"] = None
        self.__dict__["_on_chunk"] = on_chunk
        self.__dict__["_on_done"] = on_done
        self.__dict__["_done"] = False

    def __iter__(self) -> "StreamProxy":
        return self

    def __next__(self) -> Any:
        if self._iter is None:
            self.__dict__["_iter"] = iter(self._stream)
        try:
            chunk = next(self._iter)
        except StopIteration:
            self._finish(None)
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        try:
            self._on_chunk(chunk)
        except Exception:
            pass
        return chunk

    def __enter__(self) -> "StreamProxy":
        enter = getattr(self._stream, "__enter__", None)
        if enter is not None:
            enter()
        return self

    def __exit__(self, *exc: Any) -> Any:
        self._finish(exc[1] if len(exc) > 1 and isinstance(exc[1], Exception) else None)
        leave = getattr(self._stream, "__exit__", None)
        return leave(*exc) if leave is not None else None

    def close(self) -> Any:
        self._finish(None)
        close = getattr(self._stream, "close", None)
        return close() if close is not None else None

    def _finish(self, error: Optional[BaseException]) -> None:
        if self.__dict__.get("_done", True):
            return
        self.__dict__["_done"] = True
        try:
            self._on_done(error)
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError(name)
        return getattr(stream, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._stream, name, value)

    def __del__(self) -> None:
        try:
            self._finish(None)
        except Exception:
            pass


class AsyncStreamProxy:
    """The async twin of :class:`StreamProxy`."""

    def __init__(self, stream: Any, on_chunk: Callable[[Any], None], on_done: Callable[[Optional[BaseException]], None]) -> None:
        self.__dict__["_stream"] = stream
        self.__dict__["_iter"] = None
        self.__dict__["_on_chunk"] = on_chunk
        self.__dict__["_on_done"] = on_done
        self.__dict__["_done"] = False

    def __aiter__(self) -> "AsyncStreamProxy":
        return self

    async def __anext__(self) -> Any:
        if self._iter is None:
            self.__dict__["_iter"] = self._stream.__aiter__()
        try:
            chunk = await self._iter.__anext__()
        except StopAsyncIteration:
            self._finish(None)
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        try:
            self._on_chunk(chunk)
        except Exception:
            pass
        return chunk

    async def __aenter__(self) -> "AsyncStreamProxy":
        enter = getattr(self._stream, "__aenter__", None)
        if enter is not None:
            await enter()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        self._finish(exc[1] if len(exc) > 1 and isinstance(exc[1], Exception) else None)
        leave = getattr(self._stream, "__aexit__", None)
        return (await leave(*exc)) if leave is not None else None

    async def close(self) -> Any:
        self._finish(None)
        close = getattr(self._stream, "close", None) or getattr(self._stream, "aclose", None)
        if close is None:
            return None
        result = close()
        if inspect.isawaitable(result):
            return await result
        return result

    aclose = close

    def _finish(self, error: Optional[BaseException]) -> None:
        if self.__dict__.get("_done", True):
            return
        self.__dict__["_done"] = True
        try:
            self._on_done(error)
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError(name)
        return getattr(stream, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._stream, name, value)

    def __del__(self) -> None:
        try:
            self._finish(None)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Small readers shared by integrations
# ---------------------------------------------------------------------------


def get(obj: Any, *path: str, default: Any = None) -> Any:
    """Read ``obj.a.b`` or ``obj["a"]["b"]``, whichever exists."""
    current = obj
    for key in path:
        if current is None:
            return default
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
    return default if current is None else current


def given(kwargs: Dict[str, Any], *names: str) -> Dict[str, Any]:
    """The named kwargs that were actually passed (not None/NOT_GIVEN/Omit)."""
    from .._serialize import is_given

    return {name: kwargs[name] for name in names if name in kwargs and is_given(kwargs[name])}


def provider_from_url(url: Any, default: str) -> str:
    text = str(url or "").lower()
    for needle, provider in (
        ("openai.azure.com", "azure"),
        ("azure", "azure"),
        ("openrouter.ai", "openrouter"),
        ("api.groq.com", "groq"),
        ("together", "together"),
        ("fireworks.ai", "fireworks"),
        ("api.deepseek.com", "deepseek"),
        ("api.x.ai", "xai"),
        ("api.mistral.ai", "mistral"),
        ("generativelanguage.googleapis.com", "google"),
        ("cerebras", "cerebras"),
        ("perplexity", "perplexity"),
        ("databricks", "databricks"),
        ("integrate.api.nvidia.com", "nvidia"),
        ("huggingface", "huggingface"),
        ("localhost", "self-hosted"),
        ("127.0.0.1", "self-hosted"),
    ):
        if needle in text:
            return provider
    return default


def message_text(content: Any) -> Any:
    """Join the text parts of a message content list; leave strings alone."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            text = get(part, "text")
            if isinstance(text, str):
                texts.append(text)
        if texts and len(texts) == len(content):
            return "".join(texts)
    return content


_CLASS_PROVIDERS = (
    ("azure", "azure"),
    ("openai", "openai"),
    ("anthropic", "anthropic"),
    ("claude", "anthropic"),
    ("vertex", "google"),
    ("gemini", "google"),
    ("google", "google"),
    ("bedrock", "bedrock"),
    ("mistral", "mistral"),
    ("cohere", "cohere"),
    ("groq", "groq"),
    ("ollama", "ollama"),
    ("deepseek", "deepseek"),
    ("fireworks", "fireworks"),
    ("together", "together"),
    ("xai", "xai"),
    ("huggingface", "huggingface"),
    ("litellm", "litellm"),
)


def provider_from_class(name: Any) -> Optional[str]:
    """A provider from a framework class name such as ``ChatOpenAI``."""
    text = str(name or "").lower()
    for needle, provider in _CLASS_PROVIDERS:
        if needle in text:
            return provider
    return None


# ---------------------------------------------------------------------------
# Framework methods (agents, tasks, tools)
# ---------------------------------------------------------------------------


class Step:
    """How to trace a framework method. ``describe(instance, args, kwargs)``
    returns ``{name, input, attributes, agent, tool}`` (or None to skip);
    ``finish(span, result)`` fills the span from the result."""

    def __init__(
        self,
        kind: str,
        describe: Callable[[Any, tuple, dict], Optional[Dict[str, Any]]],
        finish: Optional[Callable[[Span, Any], None]] = None,
    ) -> None:
        self.kind = kind
        self.describe = describe
        self.finish = finish


# (id(instance), kind) pairs being traced, so a method that calls another
# patched method of the same object (kickoff_async -> kickoff) opens one span
_in_step: "contextvars.ContextVar[tuple]" = contextvars.ContextVar("caudals_in_step", default=())


def _step_begin(step: Step, args: tuple, kwargs: dict) -> Optional[Tuple[Span, Any, Any]]:
    if not tracing_on():
        return None
    instance = args[0] if args else None
    key = (id(instance), step.kind)
    if key in _in_step.get():
        return None
    try:
        info = step.describe(instance, args[1:], kwargs)
    except Exception as exc:
        logger.debug("Caudals: could not describe a %s step: %s", step.kind, exc)
        return None
    if info is None:
        return None
    try:
        span = start_span(step.kind, info.get("name") or step.kind, input=info["input"] if "input" in info else UNSET, attributes=info.get("attributes"))
        if info.get("agent"):
            span.set_agent(info["agent"])
        if info.get("tool"):
            tool = info["tool"]
            span.set_tool(tool.get("name"), call_id=tool.get("call_id"), arguments=tool.get("arguments", UNSET))
        token = activate(span.trace, span)
        guard = _in_step.set(_in_step.get() + (key,))
    except Exception as exc:
        logger.debug("Caudals: could not start a %s span: %s", step.kind, exc)
        return None
    return span, token, guard


def _step_end(step: Step, state: Tuple[Span, Any, Any], result: Any = None, error: Optional[BaseException] = None) -> None:
    span, token, guard = state
    if guard is not None:
        try:
            _in_step.reset(guard)
        except ValueError:
            pass
    if token is not None:
        deactivate(token)
    if error is None and step.finish is not None:
        try:
            step.finish(span, result)
        except Exception as exc:
            logger.debug("Caudals: could not read a %s result: %s", step.kind, exc)
    span.end(error=error)


class _AsyncCMProxy:
    """Ends the span when an async context manager (``run_stream``) exits."""

    def __init__(self, cm: Any, step: Step, state: Tuple[Span, Any, Any], key: Any) -> None:
        self._cm = cm
        self._step = step
        self._state = state
        self._key = key
        self._value: Any = None
        self._token: Any = None
        self._guard: Any = None

    def _leave(self) -> None:
        if self._guard is not None:
            try:
                _in_step.reset(self._guard)
            except ValueError:
                pass
            self._guard = None
        if self._token is not None:
            deactivate(self._token)
            self._token = None

    async def __aenter__(self) -> Any:
        span = self._state[0]
        self._token = activate(span.trace, span)  # the body runs inside the span
        self._guard = _in_step.set(_in_step.get() + (self._key,))
        try:
            self._value = await self._cm.__aenter__()
        except BaseException as exc:
            self._leave()
            _step_end(self._step, self._state, error=exc)
            raise
        return self._value

    async def __aexit__(self, *exc: Any) -> Any:
        try:
            return await self._cm.__aexit__(*exc)
        finally:
            self._leave()
            error = exc[1] if len(exc) > 1 and isinstance(exc[1], Exception) else None
            _step_end(self._step, self._state, self._value, error)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cm, name)


def step_wrapper(step: Step) -> Callable[[Callable], Callable]:
    """A wrap() factory that opens a span around a framework method."""

    def factory(original: Callable) -> Callable:
        if inspect.iscoroutinefunction(original):

            @functools.wraps(original)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                state = _step_begin(step, args, kwargs)
                if state is None:
                    return await original(*args, **kwargs)
                try:
                    result = await original(*args, **kwargs)
                except BaseException as exc:
                    _step_end(step, state, error=exc)
                    raise
                _step_end(step, state, result)
                return result

            return async_wrapper

        @functools.wraps(original)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            state = _step_begin(step, args, kwargs)
            if state is None:
                return original(*args, **kwargs)
            try:
                result = original(*args, **kwargs)
            except BaseException as exc:
                _step_end(step, state, error=exc)
                raise
            if hasattr(result, "__aenter__") and hasattr(result, "__aexit__") and not inspect.isawaitable(result):
                span, token, guard = state
                try:
                    _in_step.reset(guard)
                except ValueError:
                    pass
                deactivate(token)
                return _AsyncCMProxy(result, step, (span, None, None), (id(args[0] if args else None), step.kind))
            if inspect.iscoroutine(result):
                span, token, guard = state
                try:
                    _in_step.reset(guard)
                except ValueError:
                    pass
                deactivate(token)

                async def finish_later() -> Any:
                    try:
                        value = await result
                    except BaseException as exc:
                        span.end(error=exc)
                        raise
                    if step.finish is not None:
                        try:
                            step.finish(span, value)
                        except Exception:
                            pass
                    span.end()
                    return value

                return finish_later()
            _step_end(step, state, result)
            return result

        return sync_wrapper

    return factory
