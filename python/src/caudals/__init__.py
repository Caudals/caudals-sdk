"""Caudals SDK: trace, evaluate and monitor AI agents.

Quickstart::

    import caudals

    caudals.init(agent="patient-agent")   # reads CAUDALS_API_KEY

    @caudals.trace
    def answer(question: str) -> str:
        ...  # OpenAI, Anthropic, LangChain... calls are traced automatically

Docs: https://docs.caudals.com
"""

from ._api import agent_config, feedback
from ._client import CaudalsAPIError, CaudalsConnectionError, CaudalsError, Client
from ._evaluate import (
    CaseResult,
    EvaluationResult,
    MetricResult,
    ThresholdError,
    aevaluate,
    evaluate,
    metric,
)
from ._playground import playground
from ._sdk import flush, init, shutdown, stats
from ._tracing import (
    Span,
    Trace,
    get_current_span,
    get_current_span_id,
    get_current_trace,
    get_current_trace_id,
    session,
    span,
    trace,
    update_current_span,
    update_current_trace,
)
from ._version import __version__
from .integrations import instrument, uninstrument

__all__ = [
    "__version__",
    "init",
    "flush",
    "shutdown",
    "stats",
    "trace",
    "span",
    "session",
    "feedback",
    "agent_config",
    "evaluate",
    "aevaluate",
    "metric",
    "playground",
    "instrument",
    "uninstrument",
    "get_current_trace",
    "get_current_trace_id",
    "get_current_span",
    "get_current_span_id",
    "update_current_trace",
    "update_current_span",
    "Trace",
    "Span",
    "Client",
    "EvaluationResult",
    "CaseResult",
    "MetricResult",
    "ThresholdError",
    "CaudalsError",
    "CaudalsAPIError",
    "CaudalsConnectionError",
]
