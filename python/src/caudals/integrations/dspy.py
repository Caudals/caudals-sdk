"""DSPy: a callback registered process-wide (``dspy.utils.register_callback``
in DSPy 3.1 and later, else added to the global callbacks). Modules become
``chain`` spans (``ReAct`` and other agents ``agent``), LM calls ``llm``,
tools ``tool`` and embedder calls ``embedding``."""

from __future__ import annotations

import threading
from types import ModuleType
from typing import Any, Dict, Optional

from .._log import logger
from .._serialize import to_jsonable
from .._tracing import Span, _Frame, restore_current, set_current, start_span
from ._patch import get, tracing_on

GROUP = "dspy"
WATCH = ("dspy",)
_AGENT_MODULES = ("ReAct", "CodeAct", "ProgramOfThought", "Avatar")


class _Entry:
    __slots__ = ("span", "frame", "previous")

    def __init__(self, span: Span, frame: _Frame, previous: Optional[_Frame]) -> None:
        self.span = span
        self.frame = frame
        self.previous = previous


class _CallbackMixin:
    def _caudals_init(self) -> None:
        self._entries: Dict[str, _Entry] = {}
        self._entries_lock = threading.Lock()
        self.disabled = False

    def _open(self, call_id: str, kind: str, name: str, *, input: Any = None, model: Optional[Dict[str, Any]] = None) -> Optional[Span]:
        if self.disabled or not tracing_on():
            return None
        try:
            span = start_span(kind, name, model=model)
            if input is not None:
                span.set_input(input)
            frame, previous = set_current(span.trace, span)
            with self._entries_lock:
                self._entries[call_id] = _Entry(span, frame, previous)
            return span
        except Exception as exc:
            logger.debug("Caudals: DSPy %s start failed: %s", kind, exc)
            return None

    def _close(self, call_id: str, output: Any = None, exception: Optional[BaseException] = None) -> Optional[Span]:
        with self._entries_lock:
            entry = self._entries.pop(call_id, None)
        if entry is None:
            return None
        previous = entry.previous
        if previous is not None and previous.span is not None and previous.span.ended:
            previous = None
        restore_current(entry.frame, previous)
        return entry.span

    # modules

    def on_module_start(self, call_id: str, instance: Any, inputs: Dict[str, Any]) -> None:
        name = type(instance).__name__
        kind = "agent" if name in _AGENT_MODULES else "chain"
        span = self._open(call_id, kind, name, input=_inputs(inputs))
        if span is not None and kind == "agent":
            span.set_agent(name)

    def on_module_end(self, call_id: str, outputs: Any, exception: Optional[BaseException] = None) -> None:
        span = self._close(call_id)
        if span is not None:
            span.end(output=_prediction(outputs) if exception is None else None, error=exception)

    # language models

    def on_lm_start(self, call_id: str, instance: Any, inputs: Dict[str, Any]) -> None:
        model_name = str(get(instance, "model") or "")
        provider = model_name.split("/", 1)[0] if "/" in model_name else None
        options = inputs.get("options") if isinstance(inputs.get("options"), dict) else {}
        kwargs = dict(get(instance, "kwargs") or {})
        kwargs.update(options)
        kwargs.update(inputs.get("kwargs") or {})
        params = {k: kwargs[k] for k in ("temperature", "max_tokens", "top_p", "n", "reasoning_effort") if kwargs.get(k) is not None}
        model = {"name": model_name.split("/", 1)[-1] if provider else model_name or None, "provider": provider, "parameters": params or None}
        messages = inputs.get("messages") or kwargs.get("messages")
        prompt = inputs.get("prompt")
        self._open(call_id, "llm", "lm %s" % model_name if model_name else "lm", input=to_jsonable(messages if messages is not None else prompt), model=model)

    def on_lm_end(self, call_id: str, outputs: Any, exception: Optional[BaseException] = None) -> None:
        span = self._close(call_id)
        if span is None:
            return
        if exception is None:
            try:
                _lm_output(span, outputs)
            except Exception as exc:
                logger.debug("Caudals: could not read a DSPy LM result: %s", exc)
        span.end(error=exception)

    # tools

    def on_tool_start(self, call_id: str, instance: Any, inputs: Dict[str, Any]) -> None:
        name = str(get(instance, "name") or type(instance).__name__)
        span = self._open(call_id, "tool", name)
        if span is not None:
            arguments = inputs.get("kwargs") if isinstance(inputs, dict) and "kwargs" in inputs else inputs
            span.set_tool(name, arguments=to_jsonable(arguments))

    def on_tool_end(self, call_id: str, outputs: Any, exception: Optional[BaseException] = None) -> None:
        span = self._close(call_id)
        if span is None:
            return
        if exception is None:
            span.set_tool(result=to_jsonable(outputs))
        span.end(error=exception)

    # embeddings

    def on_embedding_start(self, call_id: str, instance: Any, inputs: Dict[str, Any]) -> None:
        model = get(instance, "model")
        name = model if isinstance(model, str) else type(model).__name__ if model is not None else "embedder"
        self._open(call_id, "embedding", "embed %s" % name, input=to_jsonable(inputs.get("inputs") if isinstance(inputs, dict) else inputs), model={"name": name})

    def on_embedding_end(self, call_id: str, outputs: Any, exception: Optional[BaseException] = None) -> None:
        span = self._close(call_id)
        if span is not None:
            count = len(outputs) if hasattr(outputs, "__len__") and exception is None else None
            span.end(output={"count": count} if count is not None else None, error=exception)


def _parts_text(message: Any) -> Any:
    content = get(message, "content")
    if content is not None:
        return content
    parts = get(message, "parts") or []
    texts = [get(p, "text") for p in parts if isinstance(get(p, "text"), str)]
    return "".join(texts) if texts else to_jsonable(parts)


def _lm_output(span: Span, outputs: Any) -> None:
    output = outputs[0] if isinstance(outputs, list) and len(outputs) == 1 else outputs
    if isinstance(output, list):
        span.set_output(to_jsonable(output))
        return
    if isinstance(output, str):
        span.set_output({"role": "assistant", "content": output})
        return
    message = get(output, "message")
    text = get(output, "text")
    out: Dict[str, Any] = {"role": "assistant", "content": text if isinstance(text, str) else _parts_text(message) if message is not None else None}
    calls = get(output, "tool_calls") or get(message, "tool_calls")
    if calls:
        out["tool_calls"] = to_jsonable(calls)
    if out["content"] is None and not calls:
        span.set_output(to_jsonable(output))
    else:
        span.set_output(out)
    usage = get(output, "usage")
    if usage is not None:
        read = get(usage, "cache_read_tokens") or get(usage, "prompt_tokens_details", "cached_tokens")
        span.set_usage(
            input_tokens=get(usage, "input_tokens") if get(usage, "input_tokens") is not None else get(usage, "prompt_tokens"),
            output_tokens=get(usage, "output_tokens") if get(usage, "output_tokens") is not None else get(usage, "completion_tokens"),
            cached_input_tokens=read,
            reasoning_tokens=get(usage, "reasoning_tokens"),
        )
    if get(output, "finish_reason"):
        span.set_attribute("finish_reason", get(output, "finish_reason"))


def _inputs(inputs: Any) -> Any:
    if isinstance(inputs, dict):
        clean = {k: v for k, v in inputs.items() if k not in ("self",)}
        kwargs = clean.pop("kwargs", None)
        if isinstance(kwargs, dict):
            clean.update(kwargs)
        if not clean.get("args"):
            clean.pop("args", None)
        return to_jsonable(clean)
    return to_jsonable(inputs)


def _prediction(outputs: Any) -> Any:
    store = getattr(outputs, "_store", None)
    if isinstance(store, dict):
        return to_jsonable(store)
    to_dict = getattr(outputs, "toDict", None)
    if callable(to_dict):
        try:
            return to_jsonable(to_dict())
        except Exception:
            pass
    return to_jsonable(outputs)


_callback: Any = None


def callback_class() -> type:
    from dspy.utils.callback import BaseCallback  # type: ignore[import-not-found]

    def __init__(self: Any) -> None:
        BaseCallback.__init__(self) if BaseCallback.__init__ is not object.__init__ else None
        self._caudals_init()

    return type("CaudalsCallback", (_CallbackMixin, BaseCallback), {"__module__": __name__, "__init__": __init__})


def patch(module: ModuleType) -> None:
    global _callback
    if _callback is not None:
        return
    try:
        _callback = callback_class()()
        from dspy.utils import callback as callback_module  # type: ignore[import-not-found]

        register = getattr(callback_module, "register_callback", None)
        if register is not None:
            register(_callback)
            return
        from dspy.dsp.utils import settings as settings_module  # type: ignore[import-not-found]

        config = getattr(settings_module, "main_thread_config", None)
        if isinstance(config, dict):
            callbacks = config.get("callbacks")
            if not isinstance(callbacks, list):
                callbacks = []
                config["callbacks"] = callbacks
            callbacks.append(_callback)
        else:
            logger.warning("Caudals: this DSPy version has no global callbacks; pass CaudalsCallback() to dspy.configure(callbacks=...)")
    except Exception as exc:
        logger.debug("Caudals: could not register the DSPy callback: %s", exc)
        _callback = None


def unpatch() -> None:
    global _callback
    if _callback is None:
        return
    _callback.disabled = True
    try:
        from dspy.utils import callback as callback_module  # type: ignore[import-not-found]

        unregister = getattr(callback_module, "unregister_callback", None)
        if unregister is not None:
            unregister(_callback)
    except Exception:
        pass
    _callback = None


def __getattr__(name: str) -> Any:  # CaudalsCallback, built on first use
    if name == "CaudalsCallback":
        return callback_class()
    raise AttributeError(name)
