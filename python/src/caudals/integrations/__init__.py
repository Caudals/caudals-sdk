"""Auto-instrumentation. ``caudals.init()`` registers a post-import hook for
every supported library; a library that is never imported is never touched,
and nothing here imports a library that is not installed.

Integrations: openai, anthropic, google_genai, bedrock, mistral, cohere,
litellm, langchain (also LangGraph), llama_index, openai_agents, crewai,
pydantic_ai, dspy, haystack.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Dict, Iterable, List, Optional

from .._log import logger
from . import _hooks

# name -> module of the integration
REGISTRY: Dict[str, str] = {
    "openai": "caudals.integrations.openai",
    "anthropic": "caudals.integrations.anthropic",
    "langchain": "caudals.integrations.langchain",
    "openai_agents": "caudals.integrations.openai_agents",
    "google_genai": "caudals.integrations.google_genai",
    "bedrock": "caudals.integrations.bedrock",
    "mistral": "caudals.integrations.mistral",
    "cohere": "caudals.integrations.cohere",
    "litellm": "caudals.integrations.litellm",
    "llama_index": "caudals.integrations.llama_index",
    "crewai": "caudals.integrations.crewai",
    "pydantic_ai": "caudals.integrations.pydantic_ai",
    "dspy": "caudals.integrations.dspy",
    "haystack": "caudals.integrations.haystack",
}
ALIASES = {
    "langgraph": "langchain",
    "llamaindex": "llama_index",
    "llama-index": "llama_index",
    "agents": "openai_agents",
    "openai-agents": "openai_agents",
    "google-genai": "google_genai",
    "gemini": "google_genai",
    "boto3": "bedrock",
    "mistralai": "mistral",
    "pydantic-ai": "pydantic_ai",
}

_enabled: List[str] = []


def _canonical(name: str) -> Optional[str]:
    key = name.strip().lower().replace(" ", "_")
    key = ALIASES.get(key, key)
    return key if key in REGISTRY else None


def _installed(watch: Iterable[str]) -> bool:
    for name in watch:
        top = name.split(".", 1)[0]
        try:
            if importlib.util.find_spec(top) is not None:
                return True
        except (ImportError, ValueError):
            continue
    return False


def instrument(names: Optional[Iterable[str]] = None) -> List[str]:
    """Turn on the named integrations (all when None). Returns the ones that
    were registered because their library is installed."""
    wanted = list(REGISTRY) if names is None else [n for n in (_canonical(x) for x in names) if n]
    if names is not None:
        unknown = [x for x in names if not _canonical(x)]
        if unknown:
            logger.warning("Caudals: unknown integrations %s; known: %s", ", ".join(unknown), ", ".join(REGISTRY))
    registered = []
    for name in wanted:
        if name in _enabled:
            registered.append(name)
            continue
        try:
            integration = importlib.import_module(REGISTRY[name])
        except Exception as exc:
            logger.warning("Caudals: could not load the %s integration: %s", name, exc)
            continue
        watch = getattr(integration, "WATCH", ())
        if not _installed(watch):
            continue
        for module_name in watch:
            _hooks.when_imported(module_name, integration.patch)
        _enabled.append(name)
        registered.append(name)
    return registered


def uninstrument(names: Optional[Iterable[str]] = None) -> None:
    """Undo integrations (all when None). Hooks that have not fired are dropped."""
    targets = list(_enabled) if names is None else [n for n in (_canonical(x) for x in names) if n]
    for name in targets:
        try:
            integration = importlib.import_module(REGISTRY[name])
            _hooks.forget(integration.patch)
            integration.unpatch()
        except Exception as exc:
            logger.debug("Caudals: could not undo %s: %s", name, exc)
        if name in _enabled:
            _enabled.remove(name)
    if names is None:
        _hooks.clear()


def enabled() -> List[str]:
    return list(_enabled)
