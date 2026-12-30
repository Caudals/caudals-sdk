"""``caudals.evaluate``: run a dataset version against a local function, in a
script or in CI, and let Caudals score it.

The flow: create a ``local`` evaluation, run the function on
every case with bounded concurrency inside a trace, compute code metrics
locally, upload results in batches of 100, complete the evaluation, poll until
it is ``completed``, ``failed`` or ``cancelled``, and return the verdicts."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import inspect
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ._answer import Answer, AnswerError, add_up, needs_loop, read_answer, read_async, read_live
from ._client import CaudalsError, Client, is_uuid
from ._ids import new_uuid
from ._live import is_live
from ._sdk import get_sdk
from ._serialize import to_jsonable
from ._tracing import Trace, activate, deactivate

RESULTS_PER_CALL = 100
# A result with long passages is not small, and the API refuses a call that is too large.
BYTES_PER_CALL = 4_500_000
TERMINAL = ("completed", "failed", "cancelled")
_TEXT_PARAMS = ("question", "text", "prompt", "message", "query")
_METRIC_PARAMS = ("output", "case", "input", "expected", "text", "messages", "raw")


class ThresholdError(CaudalsError, AssertionError):
    """The evaluation's pass rate is under the bar, or it did not complete."""


@dataclass
class MetricResult:
    metric: str
    score: Optional[float] = None
    passed: Optional[bool] = None
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in (("metric", self.metric), ("score", self.score), ("passed", self.passed), ("reason", self.reason)) if v is not None}


@dataclass
class CaseResult:
    case_id: str
    case_key: Optional[str] = None
    verdict: Optional[str] = None
    scores: List[Dict[str, Any]] = field(default_factory=list)
    output: Any = None
    latency_ms: Optional[float] = None
    trace_id: Optional[str] = None
    error: Optional[Dict[str, Any]] = None

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    @property
    def failed_metrics(self) -> List[Dict[str, Any]]:
        return [s for s in self.scores if s.get("passed") is False]


@dataclass
class EvaluationResult:
    id: str
    status: str
    pass_rate: Optional[float]
    counts: Dict[str, int]
    by_risk: Dict[str, float]
    url: Optional[str]
    results: List[CaseResult]
    min_pass_rate: Optional[float] = None
    skipped: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Completed, and at or above ``min_pass_rate`` when one was given."""
        if self.status != "completed":
            return False
        if self.min_pass_rate is None:
            return True
        return self.pass_rate is not None and self.pass_rate >= self.min_pass_rate

    @property
    def failures(self) -> List[CaseResult]:
        return [r for r in self.results if r.verdict in ("fail", "partial", "error")]

    def raise_for_threshold(self, min_pass_rate: Optional[float] = None) -> "EvaluationResult":
        """Raise :class:`ThresholdError` when the evaluation did not complete or
        its pass rate is under ``min_pass_rate`` (default: the one given to
        ``evaluate``). Returns the result otherwise, so calls can chain."""
        bar = self.min_pass_rate if min_pass_rate is None else min_pass_rate
        where = self.url or self.id
        if self.status != "completed":
            raise ThresholdError("Evaluation %s ended %s (%s)" % (self.id, self.status, where))
        if bar is not None and (self.pass_rate is None or self.pass_rate < bar):
            raise ThresholdError(
                "Pass rate %s is under the bar %s (%s)" % (_percent(self.pass_rate), _percent(bar), where)
            )
        return self

    def summary(self) -> str:
        counts = self.counts or {}
        lines = [
            "Evaluation %s %s: pass rate %s (%s passed, %s partial, %s failed, %s errors of %s)"
            % (
                self.id,
                self.status,
                _percent(self.pass_rate),
                counts.get("passed", 0),
                counts.get("partial", 0),
                counts.get("failed", 0),
                counts.get("errors", 0),
                counts.get("total", len(self.results)),
            )
        ]
        if self.by_risk:
            lines.append("By risk: " + " · ".join("%s %s" % (k, _percent(v)) for k, v in self.by_risk.items()))
        if self.skipped:
            lines.append("Skipped %d multi-turn scenario cases: %s" % (len(self.skipped), ", ".join(self.skipped)))
        if self.min_pass_rate is not None:
            lines.append("Bar %s: %s" % (_percent(self.min_pass_rate), "passed" if self.passed else "NOT MET"))
        if self.url:
            lines.append(self.url)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "pass_rate": self.pass_rate,
            "counts": self.counts,
            "by_risk": self.by_risk,
            "url": self.url,
            "min_pass_rate": self.min_pass_rate,
            "passed": self.passed,
            "skipped": self.skipped,
            "results": [r.__dict__ for r in self.results],
        }

    def __str__(self) -> str:
        return self.summary()


def _percent(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return "%.1f%%" % (float(value) * 100)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def metric(name: Any = None, *, threshold: float = 0.5) -> Any:
    """Name a code metric, or change the score at which it passes::

        @caudals.metric("contains-disclaimer")
        def disclaimer(output, case):
            return "not a diagnosis" in output.lower()
    """

    def decorate(fn: Callable) -> Callable:
        fn.__caudals_metric__ = {"name": metric_name, "threshold": threshold}  # type: ignore[attr-defined]
        return fn

    if callable(name):
        metric_name = None
        return decorate(name)
    metric_name = name
    return decorate


def _kebab(text: str) -> str:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", text)
    text = re.sub(r"[^A-Za-z0-9]+", "-", text)
    return text.strip("-").lower() or "metric"


def metric_name(fn: Callable) -> str:
    meta = getattr(fn, "__caudals_metric__", None) or {}
    if meta.get("name"):
        return str(meta["name"])
    name = getattr(fn, "__name__", None) or type(fn).__name__
    if name == "<lambda>":
        return "lambda-metric"
    return _kebab(name)


def _finite(value: Any) -> float:
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise ValueError("the metric returned a score that is not a finite number")
    return number


def normalize_score(name: str, value: Any, threshold: float = 0.5) -> Optional[Dict[str, Any]]:
    """A metric's return value as ``{metric, score, passed, reason}``."""
    if value is None:
        return None
    if isinstance(value, MetricResult):
        value = value.to_dict()
    if isinstance(value, bool):
        return {"metric": name, "score": 1.0 if value else 0.0, "passed": value}
    if isinstance(value, (int, float)):
        return {"metric": name, "score": _finite(value), "passed": float(value) >= threshold}
    if isinstance(value, tuple):
        value = dict(zip(("score", "passed", "reason"), value))
    if isinstance(value, dict):
        score = value.get("score")
        passed = value.get("passed")
        if score is not None:
            score = _finite(score)
        if passed is None and score is None:
            raise TypeError("a metric's result needs a score or passed")
        if passed is None:
            passed = score >= threshold
        if score is None:
            score = 1.0 if passed else 0.0
        out: Dict[str, Any] = {"metric": str(value.get("metric") or name), "score": score, "passed": bool(passed)}
        if value.get("reason") is not None:
            out["reason"] = str(value["reason"])
        return out
    raise TypeError("a metric returns a bool, a number, or {score, passed, reason}; got %s" % type(value).__name__)


def _metric_call(fn: Callable, raw: Any, output: Dict[str, Any], case: Dict[str, Any]) -> Any:
    """Call a code metric. Positionally it gets ``(output, case)`` where
    ``output`` is the answer text; by name it may also ask for ``raw`` (what
    the agent returned), ``messages`` (the conversation, for multi-turn
    cases), ``input`` and ``expected``."""
    text = output_text(output)
    case_input = case.get("input") if isinstance(case.get("input"), dict) else {}
    available = {
        "output": text,
        "text": text,
        "raw": raw,
        "case": case,
        "input": case.get("input"),
        "expected": case.get("expected"),
        "messages": output.get("messages") or (case_input or {}).get("messages"),
    }
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        ]
    except (TypeError, ValueError):
        return fn(text, case)
    if params and all(p.name in _METRIC_PARAMS for p in params):
        return fn(**{p.name: available[p.name] for p in params})
    positional = [p for p in params if p.kind != p.KEYWORD_ONLY]
    return fn(*(text, case)[: max(len(positional), 1)])


# ---------------------------------------------------------------------------
# Inputs and outputs
# ---------------------------------------------------------------------------


_ROLES = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool", "function": "tool"}


def message_dict(message: Any) -> Dict[str, Any]:
    """A chat message as ``{role, content}`` from a dict or a framework object."""
    if isinstance(message, dict):
        return {"role": message.get("role", "user"), "content": message.get("content")}
    role = getattr(message, "role", None) or _ROLES.get(getattr(message, "type", ""), "assistant")
    return {"role": role, "content": to_jsonable(getattr(message, "content", None))}


def _role(message: Any) -> Any:
    return message_dict(message)["role"]


def to_answer(raw: Any) -> Answer:
    return read_answer(raw, normalize_output, _role)


def last_user_text(messages: Sequence[Any]) -> str:
    for message in reversed(list(messages or [])):
        item = message_dict(message)
        if item.get("role") == "user":
            content = item.get("content")
            return content if isinstance(content, str) else json.dumps(to_jsonable(content), ensure_ascii=False)
    return ""


def whole_input(case: Dict[str, Any]) -> Dict[str, Any]:
    """The case with its input written both ways. A question comes as ``text`` or
    as ``messages``, and the agent reads whichever it wants."""
    given = case.get("input") or {}
    messages, text = given.get("messages"), given.get("text")
    if not messages and isinstance(text, str) and text:
        messages = [{"role": "user", "content": text}]
    elif messages and not text:
        text = last_user_text(messages)
    return dict(case, input={**given, **({"messages": messages} if messages else {}), **({"text": text} if text else {})})


def _text_of(value: Any) -> Optional[str]:
    """Read the answer text from common framework results."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    for attr in ("output_text", "final_output", "output"):
        found = getattr(value, attr, None)
        if isinstance(found, str):
            return found
    choices = getattr(value, "choices", None)
    if choices:
        content = getattr(getattr(choices[0], "message", None), "content", None)
        if isinstance(content, str):
            return content
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # Anthropic content blocks
        texts = [getattr(b, "text", None) or (b.get("text") if isinstance(b, dict) else None) for b in content]
        texts = [t for t in texts if isinstance(t, str)]
        if texts:
            return "".join(texts)
    final = getattr(value, "final_output", None)
    if final is not None:
        return str(final)
    text = getattr(value, "text", None)
    return text if isinstance(text, str) else None


def normalize_output(value: Any) -> Dict[str, Any]:
    """The agent's return value as ``{"text": ...}`` or ``{"messages": [...]}``."""
    if value is None:
        return {"text": ""}
    if isinstance(value, str):
        return {"text": value}
    if isinstance(value, dict):
        messages = value.get("messages")
        if isinstance(messages, list) and messages and set(value) <= {"messages", "text"}:
            return {"messages": [message_dict(m) for m in messages]}
        for key in ("text", "output", "answer", "content", "response"):
            if isinstance(value.get(key), str):
                return {"text": value[key]}
        if isinstance(messages, list) and messages:
            # a LangGraph state: answer with its last message
            last = message_dict(messages[-1])
            content = last.get("content")
            return {"text": content if isinstance(content, str) else json.dumps(to_jsonable(content), ensure_ascii=False)}
        return {"text": json.dumps(to_jsonable(value), ensure_ascii=False)}
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(m, dict) and "role" in m or hasattr(m, "type") and hasattr(m, "content") for m in value):
            return {"messages": [message_dict(m) for m in value]}
        return {"text": json.dumps(to_jsonable(list(value)), ensure_ascii=False)}
    text = _text_of(value)
    if text is not None:
        return {"text": text}
    return {"text": str(value)}


def output_text(output: Dict[str, Any]) -> str:
    if "text" in output:
        return str(output.get("text") or "")
    messages = output.get("messages") or []
    for message in reversed(messages):
        if message.get("role") == "assistant":
            content = message.get("content")
            return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return ""


def _style(fn: Callable) -> Tuple[str, bool]:
    """How to call the agent: by its first parameter's name. Returns
    (style, wants_case) where style is input, messages, text, case or none."""
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        return "input", False
    if not params:
        return "none", False
    first = params[0].name
    wants_case = len(params) > 1 and params[1].name == "case"
    if first == "messages":
        return "messages", wants_case
    if first in _TEXT_PARAMS:
        return "text", wants_case
    if first == "case":
        return "case", False
    return "input", wants_case


def _agent_args(style: str, wants_case: bool, case: Dict[str, Any], messages: Optional[List[Any]] = None) -> tuple:
    value = case.get("input") or {}
    if messages is not None:
        value = dict(value, messages=messages) if isinstance(value, dict) else {"messages": messages}
    if style == "messages":
        args: tuple = (list((value or {}).get("messages") or []),)
    elif style == "text":
        args = (last_user_text((value or {}).get("messages") or []),)
    elif style == "case":
        args = (dict(case, input=value),)
    elif style == "none":
        args = ()
    else:
        args = (value,)
    if wants_case:
        args = args + (case,)
    return args


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


class _Runner:
    def __init__(
        self,
        *,
        fn: Callable,
        code_metrics: List[Callable],
        simulate_user: Optional[Callable],
        evaluation_id: str,
        environment: str,
        concurrency: int,
        agent: Optional[str] = None,
    ) -> None:
        self.fn = fn
        self.agent = agent
        self.is_async = inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__call__", None))
        self.style, self.wants_case = _style(fn)
        self.code_metrics = code_metrics
        self.simulate_user = simulate_user
        self.evaluation_id = evaluation_id
        self.environment = environment
        self.semaphore = asyncio.Semaphore(max(1, int(concurrency)))
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(concurrency)), thread_name_prefix="caudals-eval")

    def _trace(self, case: Dict[str, Any]) -> Trace:
        return Trace(
            name="evaluation %s" % (case.get("key") or case.get("id")),
            agent=self.agent,
            environment=self.environment,
            metadata={
                "caudals_evaluation_id": self.evaluation_id,
                "caudals_case_id": case.get("id"),
                "caudals_case_key": case.get("key"),
            },
            tags=["evaluation"],
            input={k: v for k, v in (case.get("input") or {}).items() if k != "text" or not case["input"].get("messages")},
            sampled=True,
        )

    async def _call_agent(self, trace: Trace, args: tuple) -> Any:
        """Call the agent with ``trace`` current, in a worker thread when sync."""
        if self.is_async:
            token = activate(trace)
            try:
                value = await read_async(await self.fn(*args))
            finally:
                deactivate(token)
        else:
            value = await self._in_thread(trace, lambda: self.fn(*args))
            if needs_loop(value):
                token = activate(trace)
                try:
                    value = await read_async(value)
                finally:
                    deactivate(token)
        return await self._in_thread(trace, lambda: value) if is_live(value) else value

    async def _in_thread(self, trace: Trace, fn: Callable[[], Any]) -> Any:
        """A generator runs as it is read, so that happens here too."""

        def run() -> Any:
            token = activate(trace)
            try:
                return read_live(fn())
            finally:
                deactivate(token)

        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()
        return await loop.run_in_executor(self.executor, ctx.run, run)

    async def _ask(self, trace: Trace, case: Dict[str, Any], messages: Optional[List[Any]] = None) -> Answer:
        """One answer of the agent. An answer that cannot be read is an error of
        its question, as one that raises."""
        raw = await self._call_agent(trace, _agent_args(self.style, self.wants_case, case, messages))
        try:
            return to_answer(raw)
        except AnswerError as exc:
            raise TypeError("The answer to %s cannot be scored: %s" % (case.get("key") or case.get("id"), exc)) from None

    async def run_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        async with self.semaphore:
            trace = self._trace(case)
            started = time.perf_counter()
            answer: Optional[Answer] = None
            error: Optional[Dict[str, str]] = None
            try:
                answer = await (self._run_scenario(trace, case) if case.get("scenario") else self._ask(trace, case))
            except Exception as exc:
                error = {"type": type(exc).__name__, "message": str(exc) or type(exc).__name__}
            output = answer.output if answer else None
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
            if answer and answer.latency_ms is not None:
                latency_ms = answer.latency_ms
            if error is not None:
                trace.set_error(error)
            trace.end(output=output)
            result: Dict[str, Any] = {
                "case_id": case.get("id"),
                "output": output,
                "trace_id": trace.id if trace.recording else None,
                "latency_ms": latency_ms,
                "usage": _usage(_all_usage(trace.usage, answer)),
                "error": error,
                "scores": [],
            }
            if answer is not None:
                result["scores"] = await self._score(answer.raw, answer.output, case)
            return result

    async def _run_scenario(self, trace: Trace, case: Dict[str, Any]) -> Answer:
        scenario = case.get("scenario") or {}
        assert self.simulate_user is not None
        max_turns = int(scenario.get("max_turns") or 8)
        messages: List[Dict[str, Any]] = [message_dict(m) for m in ((case.get("input") or {}).get("messages") or [])]
        answers: List[Answer] = []
        for _ in range(max_turns):
            # The question may bring the first message, which the agent answers before anybody writes another.
            if not messages or messages[-1].get("role") != "user":
                turn = await _maybe_await(self.simulate_user(scenario, list(messages)))
                if turn is None:
                    break
                messages.append(turn if isinstance(turn, dict) else {"role": "user", "content": str(turn)})
            answers.append(await self._ask(trace, case, messages))
            reply_output = answers[-1].output
            if "messages" in reply_output and reply_output["messages"]:
                messages = reply_output["messages"]
            else:
                messages.append({"role": "assistant", "content": reply_output.get("text", "")})
        output: Dict[str, Any] = {"messages": messages}
        for key in ("tool_calls", "context"):
            if any(key in a.output for a in answers):
                output[key] = [item for a in answers for item in a.output.get(key) or []]
        latencies = [a.latency_ms for a in answers if a.latency_ms is not None]
        return Answer(
            output=output,
            raw=output,
            usage=add_up([a.usage for a in answers]),
            reported_usage=add_up([a.reported_usage for a in answers]),
            latency_ms=sum(latencies) if latencies and len(latencies) == len(answers) else None,
        )

    async def _score(self, raw: Any, output: Dict[str, Any], case: Dict[str, Any]) -> List[Dict[str, Any]]:
        scores = []
        for fn in self.code_metrics:
            name = metric_name(fn)
            threshold = float((getattr(fn, "__caudals_metric__", None) or {}).get("threshold", 0.5))
            try:
                value = await _maybe_await(_metric_call(fn, raw, output, case))
                score = normalize_score(name, value, threshold)
            except Exception as exc:
                score = {"metric": name, "score": 0.0, "passed": False, "reason": "The metric raised %s: %s" % (type(exc).__name__, exc)}
            if score is not None:
                scores.append(score)
        return scores

    def close(self) -> None:
        self.executor.shutdown(wait=False)


def _usage(usage: Dict[str, float]) -> Optional[Dict[str, Any]]:
    if not usage:
        return None
    return {k: (int(v) if k != "cost_usd" and float(v).is_integer() else v) for k, v in usage.items()}


def _all_usage(seen: Dict[str, float], answer: Optional[Answer]) -> Dict[str, float]:
    """What the function says it used wins over what the trace saw."""
    if answer is None:
        return seen
    return {**seen, **answer.usage} if answer.usage else seen or answer.reported_usage or {}


def _batches(results: List[Dict[str, Any]]) -> Iterable[List[Dict[str, Any]]]:
    batch: List[Dict[str, Any]] = []
    size = 0
    for result in results:
        # Whatever the function returned, what goes out is JSON.
        clean = to_jsonable({k: v for k, v in result.items() if v is not None})
        length = len(json.dumps(clean, ensure_ascii=False, default=str).encode("utf-8", errors="replace"))
        if len(batch) >= RESULTS_PER_CALL or (batch and size + length > BYTES_PER_CALL):
            yield batch
            batch, size = [], 0
        batch.append(clean)
        size += length
    if batch:
        yield batch


def _case_error(error: Any) -> Optional[Dict[str, Any]]:
    if not error:
        return None
    return error if isinstance(error, dict) else {"type": "Error", "message": str(error)}


def _slug(agent: Any) -> Optional[str]:
    if isinstance(agent, dict):
        return agent.get("slug") or agent.get("id")
    return agent if isinstance(agent, str) else None


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print("[caudals] " + message, file=sys.stderr, flush=True)


async def aevaluate(
    agent: Callable,
    dataset: str,
    metrics: Optional[Iterable[Union[str, Callable]]] = None,
    version: Optional[Union[int, str]] = None,
    name: Optional[str] = None,
    concurrency: int = 4,
    min_pass_rate: Optional[float] = None,
    *,
    agent_slug: Optional[str] = None,
    agent_version: Optional[Union[int, str]] = None,
    simulate_user: Optional[Callable] = None,
    environment: str = "development",
    timeout: float = 1800.0,
    poll_interval: float = 2.0,
    client: Optional[Client] = None,
    verbose: bool = True,
) -> EvaluationResult:
    """The async form of :func:`evaluate`, for code already inside an event loop."""
    if not callable(agent):
        raise TypeError("agent must be the function to evaluate")
    sdk = get_sdk()
    api = client or Client(api_key=sdk.settings.api_key, base_url=sdk.settings.base_url)
    server_metrics: List[str] = []
    code_metrics: List[Callable] = []
    for item in metrics or []:
        if isinstance(item, str):
            server_metrics.append(item)
        elif callable(item):
            code_metrics.append(item)
        else:
            raise TypeError("metrics hold metric keys (str) or functions, not %r" % (item,))

    target = agent_slug or sdk.settings.agent
    dataset_obj = await asyncio.to_thread(api.resolve_dataset, str(dataset), target) if not is_uuid(str(dataset)) else {"id": str(dataset)}
    dataset_id = dataset_obj["id"]
    if not target:
        if "agent_id" not in dataset_obj:
            dataset_obj = await asyncio.to_thread(api.get_dataset, dataset_id)
        target = dataset_obj.get("agent_id")
    if not target:
        raise CaudalsError("Which agent does this evaluation belong to? Pass agent_slug= or set CAUDALS_AGENT.")

    evaluation = await asyncio.to_thread(
        api.create_evaluation,
        agent=target,
        dataset=dataset_id,
        dataset_version=version,
        agent_version=agent_version,
        metrics=server_metrics or None,
        name=name,
        mode="local",
    )
    evaluation_id = evaluation["id"]
    trace_agent = _slug(evaluation.get("agent")) or str(target)
    try:
        cases = evaluation.get("cases")
        if cases is None:
            cases = await asyncio.to_thread(api.list_cases, dataset_id, version or "latest")
        cases = [whole_input(c) for c in cases]
        runnable = [c for c in cases if not c.get("scenario") or simulate_user is not None]
        skipped = [str(c.get("key") or c.get("id")) for c in cases if c.get("scenario") and simulate_user is None]
        _say(verbose, "Evaluation %s: running %d cases with concurrency %d" % (evaluation_id, len(runnable), concurrency))
        if skipped:
            _say(
                verbose,
                "Skipping %d multi-turn scenario cases (%s): pass simulate_user= to play the user in code, "
                "or run them remotely with `caudals eval run`." % (len(skipped), ", ".join(skipped)),
            )
        runner = _Runner(
            fn=agent,
            code_metrics=code_metrics,
            simulate_user=simulate_user,
            evaluation_id=evaluation_id,
            environment=environment,
            concurrency=concurrency,
            agent=trace_agent,
        )
        try:
            results = await asyncio.gather(*(runner.run_case(c) for c in runnable))
        finally:
            runner.close()
        errors = sum(1 for r in results if r.get("error"))
        if errors:
            _say(verbose, "%d of %d cases raised; their results carry the error" % (errors, len(results)))
        for batch in _batches(results):
            await asyncio.to_thread(api.post_results, evaluation_id, batch, new_uuid())
        _say(verbose, "Uploaded %d results" % len(results))
        await asyncio.to_thread(sdk.flush, 10.0)
        await asyncio.to_thread(api.complete_evaluation, evaluation_id)
    except BaseException:
        try:
            await asyncio.to_thread(api.cancel_evaluation, evaluation_id)
        except Exception:
            pass
        raise

    _say(verbose, "Scoring…")
    deadline = time.monotonic() + timeout
    interval = max(0.05, poll_interval)
    while True:
        evaluation = await asyncio.to_thread(api.get_evaluation, evaluation_id)
        if evaluation.get("status") in TERMINAL:
            break
        if time.monotonic() >= deadline:
            raise CaudalsError(
                "Timed out after %ds waiting for evaluation %s (status %s): %s"
                % (timeout, evaluation_id, evaluation.get("status"), evaluation.get("url") or "")
            )
        await asyncio.sleep(interval)
        interval = min(interval * 1.5, 10.0)

    rows = await asyncio.to_thread(api.list_results, evaluation_id)
    errors_by_case = {r["case_id"]: r["error"] for r in results}
    case_results = [
        CaseResult(
            case_id=row.get("case_id"),
            case_key=row.get("case_key"),
            verdict=row.get("verdict"),
            scores=row.get("scores") or [],
            output=row.get("output"),
            latency_ms=row.get("latency_ms"),
            trace_id=row.get("trace_id"),
            error=errors_by_case.get(row.get("case_id")) or _case_error(row.get("error")),
        )
        for row in rows
    ]
    result = EvaluationResult(
        id=evaluation_id,
        status=evaluation.get("status", "unknown"),
        pass_rate=evaluation.get("pass_rate"),
        counts=evaluation.get("counts") or {},
        by_risk=evaluation.get("by_risk") or {},
        url=evaluation.get("url"),
        results=case_results,
        min_pass_rate=min_pass_rate,
        skipped=skipped,
        raw=evaluation,
    )
    _say(verbose, result.summary())
    return result


def evaluate(
    agent: Callable,
    dataset: str,
    metrics: Optional[Iterable[Union[str, Callable]]] = None,
    version: Optional[Union[int, str]] = None,
    name: Optional[str] = None,
    concurrency: int = 4,
    min_pass_rate: Optional[float] = None,
    *,
    agent_slug: Optional[str] = None,
    agent_version: Optional[Union[int, str]] = None,
    simulate_user: Optional[Callable] = None,
    environment: str = "development",
    timeout: float = 1800.0,
    poll_interval: float = 2.0,
    client: Optional[Client] = None,
    verbose: bool = True,
) -> EvaluationResult:
    """Run dataset ``dataset`` (an id, or a name of the agent's datasets) at
    ``version`` (default latest) against the function ``agent``, and wait for
    Caudals to score it.

    ``agent`` receives the case's input ``{"messages": [...], "text": "..."}``; if its first
    parameter is named ``messages`` it gets the list, if ``question``,
    ``text``, ``prompt``, ``message`` or ``query`` the last user message, if
    ``case`` the whole case. It may be sync or async and may return a string,
    a dict with ``text`` or ``messages``, a framework result, or a generator
    or stream of any of them. The dict may also carry ``tool_calls``
    (``[{"name", "arguments", "result"}]``, empty when no tool was called) and
    ``context`` (the text of each passage found), which the metrics about tools
    and searches need, and ``usage`` (``input_tokens``, ``output_tokens``,
    ``cost_usd``) and ``latency_ms``, which win over what the trace saw.

    ``metrics`` mixes Caudals metric keys (strings) and code metrics:
    functions of ``output`` (the answer text) and ``case`` returning a bool, a
    0-1 number or ``{score, passed, reason}``. A metric may instead name the
    parameters it wants: ``output``, ``case``, ``raw`` (what the agent
    returned), ``messages``, ``input`` and ``expected``. Multi-turn scenario cases run only with
    ``simulate_user(scenario, messages)``, which returns the next user message
    or None to stop. ``agent_slug`` names the Caudals agent when ``init`` did
    not. Call ``.raise_for_threshold()`` on the result to fail a CI job under
    ``min_pass_rate``."""
    coroutine = aevaluate(
        agent,
        dataset,
        metrics,
        version,
        name,
        concurrency,
        min_pass_rate,
        agent_slug=agent_slug,
        agent_version=agent_version,
        simulate_user=simulate_user,
        environment=environment,
        timeout=timeout,
        poll_interval=poll_interval,
        client=client,
        verbose=verbose,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    coroutine.close()
    raise CaudalsError("caudals.evaluate() was called inside a running event loop; use `await caudals.aevaluate(...)`.")
