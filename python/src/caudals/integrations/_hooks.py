"""Post-import hooks: run a callback when a module is imported, or at once if
it already is. Integrations use them so that ``caudals.init()`` never imports
a library itself and the order of ``init()`` and the library's import does
not matter."""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
import threading
from types import ModuleType
from typing import Callable, Dict, List

from .._log import logger

Callback = Callable[[ModuleType], None]

_hooks: Dict[str, List[Callback]] = {}
_lock = threading.RLock()
_finder = None


def _ready(module: ModuleType) -> bool:
    spec = getattr(module, "__spec__", None)
    return not getattr(spec, "_initializing", False)


def _run(callback: Callback, module: ModuleType) -> None:
    try:
        callback(module)
    except Exception as exc:
        logger.warning("Caudals: instrumenting %s failed: %s", getattr(module, "__name__", module), exc)


def when_imported(name: str, callback: Callback) -> None:
    with _lock:
        module = sys.modules.get(name)
        if module is not None and _ready(module):
            run_now = True
        else:
            run_now = False
            _hooks.setdefault(name, []).append(callback)
            _install()
    if run_now:
        _run(callback, module)  # type: ignore[arg-type]


def forget(callback: Callback) -> None:
    """Drop the pending hooks that would run ``callback``."""
    with _lock:
        for name in list(_hooks):
            _hooks[name] = [c for c in _hooks[name] if c is not callback]
            if not _hooks[name]:
                del _hooks[name]


def clear() -> None:
    with _lock:
        _hooks.clear()


def _fire(name: str, module: ModuleType) -> None:
    with _lock:
        callbacks = _hooks.pop(name, [])
    for callback in callbacks:
        _run(callback, module)


class _Loader(importlib.abc.Loader):
    def __init__(self, loader: importlib.abc.Loader, name: str) -> None:
        self._loader = loader
        self._name = name

    def create_module(self, spec):  # type: ignore[no-untyped-def]
        create = getattr(self._loader, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module: ModuleType) -> None:
        self._loader.exec_module(module)  # type: ignore[attr-defined]
        try:
            module.__loader__ = self._loader
            if module.__spec__ is not None:
                module.__spec__.loader = self._loader
        except Exception:
            pass
        _fire(self._name, module)

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        return getattr(self._loader, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._local = threading.local()

    def find_spec(self, fullname, path=None, target=None):  # type: ignore[no-untyped-def]
        if fullname not in _hooks:
            return None
        busy = getattr(self._local, "names", None)
        if busy is None:
            busy = self._local.names = set()
        if fullname in busy:
            return None
        busy.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            return None
        finally:
            busy.discard(fullname)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        spec.loader = _Loader(spec.loader, fullname)
        return spec


def _install() -> None:
    global _finder
    if _finder is None:
        _finder = _Finder()
        sys.meta_path.insert(0, _finder)
