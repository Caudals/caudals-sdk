"""Send OpenTelemetry spans to Caudals, for libraries that only speak
OpenTelemetry (OpenLLMetry, OpenInference, the GenAI conventions).

Needs the ``otel`` extra: ``pip install "caudals[otel]"``.

    import caudals
    from caudals.otel import add_caudals_exporter

    caudals.init(agent="patient-agent")
    add_caudals_exporter()  # on the global tracer provider

Spans go to ``POST /otlp/v1/traces``. Caudals reads the agent from the
``caudals.agent`` resource attribute (else ``service.name``) and the
environment from ``deployment.environment.name``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ._config import resolve_settings
from ._client import CaudalsError
from ._sdk import get_sdk, is_initialized
from ._version import __version__ as VERSION

__all__ = ["add_caudals_exporter", "caudals_exporter", "caudals_resource"]


def _settings(api_key: Optional[str], base_url: Optional[str], agent: Optional[str], environment: Optional[str]) -> Any:
    if is_initialized():
        current = get_sdk().settings
        return resolve_settings(
            api_key=api_key or current.api_key,
            base_url=base_url or current.base_url,
            agent=agent or current.agent,
            environment=environment or current.environment,
        )
    return resolve_settings(api_key=api_key, base_url=base_url, agent=agent, environment=environment)


def caudals_exporter(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    *,
    timeout: float = 10.0,
    headers: Optional[Dict[str, str]] = None,
) -> Any:
    """An OTLP/HTTP span exporter pointed at Caudals."""
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CaudalsError('The OpenTelemetry exporter is not installed: pip install "caudals[otel]"') from exc
    settings = _settings(api_key, base_url, None, None)
    if not settings.api_key:
        raise CaudalsError("No Caudals API key: pass api_key, set CAUDALS_API_KEY or run `caudals login`")
    all_headers = {"Authorization": "Bearer %s" % settings.api_key, "User-Agent": "caudals-python/%s otel" % VERSION}
    all_headers.update(headers or {})
    return OTLPSpanExporter(endpoint="%s/otlp/v1/traces" % settings.base_url, headers=all_headers, timeout=timeout)


def caudals_resource(agent: Optional[str] = None, environment: Optional[str] = None, **attributes: Any) -> Any:
    """An OpenTelemetry resource naming the agent and environment."""
    from opentelemetry.sdk.resources import Resource  # type: ignore[import-not-found]

    settings = _settings(None, None, agent, environment)
    values: Dict[str, Any] = {"deployment.environment.name": settings.environment}
    if settings.agent:
        values["caudals.agent"] = settings.agent
        values["service.name"] = settings.agent
    values.update(attributes)
    return Resource.create(values)


def add_caudals_exporter(
    provider: Any = None,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    agent: Optional[str] = None,
    environment: Optional[str] = None,
) -> Any:
    """Export the spans of ``provider`` (default: the global tracer provider,
    created with a Caudals resource if there is none yet) to Caudals with a
    batch span processor. Returns the provider."""
    try:
        from opentelemetry import trace as otel_trace  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace import TracerProvider  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace.export import BatchSpanProcessor  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CaudalsError('OpenTelemetry is not installed: pip install "caudals[otel]"') from exc
    if provider is None:
        provider = otel_trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            provider = TracerProvider(resource=caudals_resource(agent, environment))
            otel_trace.set_tracer_provider(provider)
    provider.add_span_processor(BatchSpanProcessor(caudals_exporter(api_key, base_url)))
    return provider
