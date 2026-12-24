"""Fake library modules for the integration tests. Each fake mirrors only the
module paths, class names and method signatures an integration patches, and
answers with canned objects. Nothing here talks to a network."""

from __future__ import annotations

import importlib.machinery
import sys
import types
from types import SimpleNamespace as NS
from typing import Any, Dict, Iterable, List

import pytest

import caudals


def install(monkeypatch: pytest.MonkeyPatch, modules: Dict[str, Dict[str, Any]]) -> Dict[str, types.ModuleType]:
    """Put fake modules in ``sys.modules`` for the length of a test. The
    first one is the top-level package an integration watches."""
    made: Dict[str, types.ModuleType] = {}
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        module.__path__ = []  # type: ignore[attr-defined]
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        made[name] = module
    for name, module in made.items():  # link packages to their submodules
        if "." in name:
            parent, _, child = name.rpartition(".")
            if parent in made:
                setattr(made[parent], child, module)
    return made


def instrument(name: str) -> None:
    registered = caudals.instrument([name])
    assert registered == [name], "the %s integration did not register: %s" % (name, registered)


def spans(api: Any) -> List[Dict[str, Any]]:
    assert caudals.flush(5.0), "events were left in the queue"
    return api.ingested("span")


def traces(api: Any) -> List[Dict[str, Any]]:
    assert caudals.flush(5.0), "events were left in the queue"
    return api.ingested("trace")


def by_kind(events: Iterable[Dict[str, Any]], kind: str) -> List[Dict[str, Any]]:
    return [e for e in events if e.get("kind") == kind]


def one(events: Iterable[Dict[str, Any]], **match: Any) -> Dict[str, Any]:
    found = [e for e in events if all(e.get(k) == v for k, v in match.items())]
    assert len(found) == 1, "expected one event matching %s, got %d: %s" % (match, len(found), [(e.get("kind"), e.get("name")) for e in events])
    return found[0]


def children(events: Iterable[Dict[str, Any]], parent: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [e for e in events if e.get("parent_id") == parent["id"]]


async def agen(items: Iterable[Any]) -> Any:
    for item in items:
        yield item


__all__ = ["NS", "agen", "by_kind", "children", "install", "instrument", "one", "spans", "traces"]
