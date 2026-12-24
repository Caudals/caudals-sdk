"""Feedback and agent configuration events."""

from __future__ import annotations

import inspect
import typing
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

from ._fingerprint import fingerprint
from ._ids import new_uuid, normalize_trace_id
from ._log import logger, warn_once
from ._sdk import get_sdk
from ._serialize import to_jsonable
from ._tracing import get_current_trace_id

FEEDBACK_SOURCES = ("end_user", "member", "code")
CHANNELS = ("chat", "voice", "api", "internal")


def feedback(
    trace_id: Optional[str] = None,
    score: Optional[Union[float, bool]] = None,
    comment: Optional[str] = None,
    correction: Optional[str] = None,
    *,
    name: Optional[str] = None,
    value: Optional[str] = None,
    span_id: Optional[str] = None,
    user_id: Optional[str] = None,
    source: Optional[str] = None,
    id: Optional[str] = None,
) -> Optional[str]:
    """Record a rating, correction or comment on a trace. Thumbs up is
    ``score=1``, thumbs down ``score=0``. ``trace_id`` defaults to the current
    trace. Returns the feedback id (pass it again as ``id`` to update the same
    feedback), or None when nothing was recorded. Never raises."""
    try:
        sdk = get_sdk()
        target = trace_id or get_current_trace_id()
        if not target:
            logger.warning("Caudals: feedback needs a trace_id (none given and no current trace)")
            return None
        feedback_id = str(id) if id else new_uuid()
        event: Dict[str, Any] = {"type": "feedback", "id": feedback_id, "trace_id": normalize_trace_id(target)}
        if span_id:
            event["span_id"] = str(span_id)
        if name:
            event["name"] = str(name)
        if score is not None:
            if isinstance(score, bool):
                event["score"] = 1 if score else 0
            else:
                try:
                    event["score"] = float(score) if not isinstance(score, int) else score
                except (TypeError, ValueError):
                    logger.warning("Caudals: feedback score %r is not a number; leaving it out", score)
        if value is not None:
            event["value"] = str(value)
        if comment is not None:
            event["comment"] = str(sdk.apply_mask(str(comment)))
        if correction is not None:
            event["correction"] = str(sdk.apply_mask(str(correction)))
        if user_id is not None:
            event["user_id"] = str(user_id)
        if source is not None:
            if source in FEEDBACK_SOURCES:
                event["source"] = source
            else:
                logger.warning(
                    "Caudals: feedback source %r is not one of %s; leaving it out", source, ", ".join(FEEDBACK_SOURCES)
                )
        if not sdk.active:
            return feedback_id
        sdk.emit(event)
        return feedback_id
    except Exception as exc:
        logger.warning("Caudals: could not record feedback: %s", exc)
        return None


def agent_config(
    agent: Optional[str] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    channel: Optional[str] = None,
    framework: Optional[str] = None,
    prompts: Any = None,
    models: Any = None,
    tools: Any = None,
    sub_agents: Optional[Iterable[str]] = None,
    channels: Optional[Iterable[Any]] = None,
    automations: Optional[Iterable[Any]] = None,
    skills: Optional[Iterable[Any]] = None,
    mcp_servers: Optional[Iterable[Any]] = None,
    knowledge: Optional[Iterable[str]] = None,
    memory: Optional[Iterable[Any]] = None,
    guardrails: Optional[Iterable[Any]] = None,
    network: Optional[Iterable[Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Report what the agent is made of: its prompts, models and tools, and
    anything else it has. What it leaves out stays as Caudals knows it. A new
    fingerprint creates a new agent version in Caudals, and later traces of the
    agent carry it. Returns the fingerprint. Never raises.

    ``prompts`` takes a string (the system prompt), a ``{name: content}`` dict
    or a list; ``models`` model names or dicts; ``tools`` dicts, functions, or
    framework tool objects. ``knowledge`` takes the names of the documents it
    reads; the other lists take names or dicts with a ``name``: ``channels``
    (``where``), ``automations`` (``trigger``, ``when``, ``description``),
    ``skills`` (``description``, ``content``), ``mcp_servers`` (``url``,
    ``tools``), ``memory`` (``description``, ``kept_for``), ``guardrails``
    (``stage``, ``description``) and ``network`` (``description``)."""
    try:
        sdk = get_sdk()
        agent = agent or sdk.settings.agent
        if not agent:
            warn_once("no-agent-config", "Caudals: agent_config needs an agent (argument, init or CAUDALS_AGENT)")
            return None
        if channel and channel not in CHANNELS:
            logger.warning("Caudals: channel %r is not one of %s", channel, ", ".join(CHANNELS))
        fields = {
            "agent": agent,
            "name": name,
            "description": description,
            "channel": channel,
            "framework": framework,
            "prompts": normalize_prompts(prompts),
            "models": normalize_models(models),
            "tools": normalize_tools(tools),
            "sub_agents": [str(s) for s in sub_agents] if sub_agents else None,
            "channels": _named(channels),
            "automations": _named(automations),
            "skills": _named(skills),
            "mcp_servers": _named(mcp_servers),
            "knowledge": [str(k) for k in knowledge] if knowledge is not None else None,
            "memory": _named(memory),
            "guardrails": _named(guardrails),
            "network": _named(network),
            "metadata": metadata,
        }
        fields = {k: to_jsonable(v) for k, v in fields.items() if v is not None}
        fp = fingerprint(fields)
        sdk.fingerprints[agent] = fp
        if sdk.active and sdk.sent_configs.add(fp):
            event = {"type": "agent_config"}
            event.update(fields)
            event["fingerprint"] = fp
            sdk.emit(event)
        return fp
    except Exception as exc:
        logger.warning("Caudals: could not record the agent configuration: %s", exc)
        return None


def _named(items: Optional[Iterable[Any]]) -> Optional[List[Any]]:
    if items is None:
        return None
    return [{"name": item} if isinstance(item, str) else item for item in items]


def normalize_prompts(prompts: Any) -> Optional[List[Dict[str, Any]]]:
    if prompts is None:
        return None
    if isinstance(prompts, str):
        return [{"name": "system", "content": prompts}]
    if isinstance(prompts, dict):
        return [{"name": str(k), "content": v} for k, v in prompts.items()]
    out = []
    for index, item in enumerate(prompts):
        if isinstance(item, str):
            out.append({"name": "system" if index == 0 else "prompt_%d" % (index + 1), "content": item})
        else:
            out.append(item)
    return out


_PROVIDER_PREFIXES = (
    (("gpt-", "o1", "o3", "o4", "chatgpt", "text-embedding", "davinci", "babbage"), "openai"),
    (("claude",), "anthropic"),
    (("gemini", "gemma"), "google"),
    (("mistral", "magistral", "codestral", "ministral", "pixtral"), "mistral"),
    (("command", "embed-", "rerank-"), "cohere"),
    (("deepseek",), "deepseek"),
    (("grok",), "xai"),
    (("llama", "meta-llama"), "meta"),
)


def guess_provider(model: str) -> Optional[str]:
    text = model.lower()
    if "/" in text:
        return text.split("/", 1)[0]
    for prefixes, provider in _PROVIDER_PREFIXES:
        if text.startswith(prefixes):
            return provider
    return None


def normalize_models(models: Any) -> Optional[List[Dict[str, Any]]]:
    if models is None:
        return None
    if isinstance(models, (str, dict)):
        models = [models]
    out = []
    for item in models:
        if isinstance(item, str):
            entry: Dict[str, Any] = {"name": item}
            provider = guess_provider(item)
            if provider:
                entry["provider"] = provider
            out.append(entry)
        else:
            out.append(item)
    return out


def normalize_tools(tools: Any) -> Optional[List[Dict[str, Any]]]:
    if tools is None:
        return None
    if not isinstance(tools, (list, tuple)):
        tools = [tools]
    return [tool_definition(t) for t in tools]


def tool_definition(tool: Any) -> Dict[str, Any]:
    """``{name, description, parameters}`` from a dict (including the OpenAI
    ``{"type": "function", "function": ...}`` shape), a framework tool object,
    or a plain function."""
    if isinstance(tool, dict):
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            tool = tool["function"]
        out = {k: tool[k] for k in ("name", "description") if tool.get(k) is not None}
        params = tool.get("parameters") or tool.get("input_schema") or tool.get("inputSchema")
        if params is not None:
            out["parameters"] = params
        return out or {"name": str(tool)}
    name = getattr(tool, "name", None)
    if isinstance(name, str) and not inspect.isfunction(tool):
        out = {"name": name}
        description = getattr(tool, "description", None)
        if description:
            out["description"] = str(description)
        for attr in ("params_json_schema", "args_schema", "parameters", "input_schema"):
            schema = getattr(tool, attr, None)
            if schema is None:
                continue
            if isinstance(schema, dict):
                out["parameters"] = schema
                break
            to_schema = getattr(schema, "model_json_schema", None) or getattr(schema, "schema", None)
            if callable(to_schema):
                try:
                    out["parameters"] = to_schema()
                    break
                except Exception:
                    continue
        return out
    if callable(tool):
        return function_schema(tool)
    return {"name": str(tool)}


_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def function_schema(fn: Callable) -> Dict[str, Any]:
    """A JSON Schema of a function's parameters from its type hints."""
    out: Dict[str, Any] = {"name": getattr(fn, "__name__", "tool")}
    doc = inspect.getdoc(fn)
    if doc:
        out["description"] = doc.split("\n\n", 1)[0].strip()
    try:
        sig = inspect.signature(fn)
        hints = typing.get_type_hints(fn)
    except Exception:
        return out
    properties: Dict[str, Any] = {}
    required: List[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls") or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        properties[pname] = _schema_for(hints.get(pname))
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    schema: Dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    out["parameters"] = schema
    return out


def _schema_for(hint: Any) -> Dict[str, Any]:
    if hint is None:
        return {}
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is Union:
        others = [a for a in args if a is not type(None)]
        return _schema_for(others[0]) if len(others) == 1 else {}
    if origin in (list, tuple, set, frozenset):
        schema: Dict[str, Any] = {"type": "array"}
        if args:
            schema["items"] = _schema_for(args[0])
        return schema
    if origin is dict:
        return {"type": "object"}
    if getattr(typing, "Literal", None) is not None and origin is typing.Literal:
        return {"enum": list(args)}
    if hint in _JSON_TYPES:
        return {"type": _JSON_TYPES[hint]}
    return {}
