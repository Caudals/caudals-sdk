"""The SDK's logger. Errors from tracing never reach the host application:
they are logged here instead."""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger("caudals")

_warned: set = set()
_warned_lock = threading.Lock()


def warn_once(key: str, message: str, *args: object) -> None:
    """Log a warning the first time ``key`` is seen in this process."""
    with _warned_lock:
        if key in _warned:
            return
        _warned.add(key)
    logger.warning(message, *args)


def reset_warnings() -> None:
    with _warned_lock:
        _warned.clear()


def enable_debug() -> None:
    """Turn on debug logs, printed to stderr unless the app configured logging."""
    logger.setLevel(logging.DEBUG)
    if not logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[caudals] %(levelname)s %(message)s"))
        logger.addHandler(handler)
