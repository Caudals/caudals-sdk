"""The process-wide SDK state: settings, the exporter, sampling and masking."""

from __future__ import annotations

import random
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, Optional, Union

from ._config import ENVIRONMENTS, Settings, resolve_settings
from ._exporter import Exporter
from ._log import enable_debug, logger, warn_once
from ._serialize import to_jsonable, truncate

MASK_FAILED = "[masking failed]"


class _BoundedSet:
    """Remembers the last ``size`` keys (sessions and configs already sent)."""

    def __init__(self, size: int = 10_000) -> None:
        self._data: "OrderedDict[str, None]" = OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    def add(self, key: str) -> bool:
        """Add ``key``; returns False when it was already there."""
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return False
            self._data[key] = None
            if len(self._data) > self._size:
                self._data.popitem(last=False)
            return True


class SDK:
    def __init__(
        self,
        settings: Settings,
        *,
        sample_rate: float = 1.0,
        mask: Optional[Callable[[Any], Any]] = None,
        flush_interval: float = 1.0,
        flush_at: int = 100,
        max_queue_size: int = 10_000,
        timeout: float = 10.0,
    ) -> None:
        self.settings = settings
        self.sample_rate = _clamp_rate(sample_rate)
        self.mask = mask
        self.fingerprints: Dict[str, str] = {}
        self.sent_sessions = _BoundedSet()
        self.sent_configs = _BoundedSet()
        self.exporter: Optional[Exporter] = None
        if settings.debug:
            enable_debug()
        if settings.environment not in ENVIRONMENTS:
            logger.warning(
                "Caudals: environment %r is not one of %s", settings.environment, ", ".join(ENVIRONMENTS)
            )
        if not settings.enabled:
            logger.debug("Caudals is disabled (CAUDALS_ENABLED=false or enabled=False); nothing is sent")
        elif not settings.api_key:
            warn_once(
                "no-api-key",
                "Caudals: no API key. Set CAUDALS_API_KEY, pass api_key to caudals.init(), "
                "or run `caudals login`. Nothing will be sent.",
            )
        else:
            self.exporter = Exporter(
                api_key=settings.api_key,
                base_url=settings.base_url,
                flush_interval=flush_interval,
                flush_at=flush_at,
                max_queue_size=max_queue_size,
                timeout=timeout,
            )

    @property
    def active(self) -> bool:
        """True when events can be sent."""
        return self.exporter is not None

    def sample(self) -> bool:
        if not self.active:
            return False
        if self.sample_rate >= 1.0:
            return True
        return random.random() < self.sample_rate

    def apply_mask(self, value: Any) -> Any:
        if value is None or self.mask is None:
            return value
        try:
            return self.mask(value)
        except Exception as exc:
            warn_once("mask-error", "Caudals: the mask function raised (%s); values become %r", exc, MASK_FAILED)
            return MASK_FAILED

    def prepare(self, value: Any, masked: bool = True) -> Any:
        """JSON-safe, masked and cut to size."""
        if value is None:
            return None
        data = to_jsonable(value)
        if masked:
            data = self.apply_mask(data)
        return truncate(to_jsonable(data))

    def emit(self, event: Dict[str, Any]) -> None:
        exporter = self.exporter
        if exporter is None:
            return
        try:
            exporter.enqueue(event)
        except Exception as exc:
            logger.warning("Caudals: could not queue an event: %s", exc)

    def flush(self, timeout: Optional[float] = None) -> bool:
        if self.exporter is None:
            return True
        try:
            return self.exporter.flush(timeout)
        except Exception as exc:
            logger.warning("Caudals: flush failed: %s", exc)
            return False

    def shutdown(self, timeout: Optional[float] = 5.0) -> None:
        if self.exporter is None:
            return
        try:
            self.exporter.shutdown(timeout)
        except Exception as exc:
            logger.warning("Caudals: shutdown failed: %s", exc)

    def stats(self) -> Dict[str, int]:
        if self.exporter is None:
            return {"queued": 0, "sent": 0, "dropped": 0, "failed": 0, "rejected": 0}
        return self.exporter.stats()


def _clamp_rate(rate: Any) -> float:
    try:
        value = float(rate)
    except (TypeError, ValueError):
        logger.warning("Caudals: sample_rate %r is not a number; using 1.0", rate)
        return 1.0
    if value < 0 or value > 1:
        logger.warning("Caudals: sample_rate %r is outside 0..1; clamping it", rate)
    return min(1.0, max(0.0, value))


_lock = threading.RLock()
_sdk: Optional[SDK] = None
_initialized = False


def get_sdk() -> SDK:
    """The current SDK. Before ``init()``, one is built from the environment so
    the decorators still work (without auto-instrumentation)."""
    global _sdk
    sdk = _sdk
    if sdk is not None:
        return sdk
    with _lock:
        if _sdk is None:
            try:
                _sdk = SDK(resolve_settings())
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Caudals: could not start from the environment: %s", exc)
                _sdk = SDK(resolve_settings(enabled=False))
        return _sdk


def init(
    api_key: Optional[str] = None,
    agent: Optional[str] = None,
    environment: Optional[str] = None,
    base_url: Optional[str] = None,
    sample_rate: float = 1.0,
    mask: Optional[Callable[[Any], Any]] = None,
    enabled: Optional[bool] = None,
    instrument: Union[bool, Iterable[str]] = True,
    *,
    release: Optional[str] = None,
    debug: Optional[bool] = None,
    flush_interval: float = 1.0,
    flush_at: int = 100,
    max_queue_size: int = 10_000,
    timeout: float = 10.0,
) -> SDK:
    """Start the SDK.

    Arguments win over ``CAUDALS_API_KEY``, ``CAUDALS_BASE_URL``,
    ``CAUDALS_AGENT``, ``CAUDALS_ENVIRONMENT`` (default ``production``) and
    ``CAUDALS_ENABLED``, which win over the key saved by ``caudals login``.
    ``instrument`` turns on auto-instrumentation of every supported library
    that is installed (``True``), none (``False``), or the named ones.
    Never raises."""
    global _sdk, _initialized
    try:
        settings = resolve_settings(
            api_key=api_key,
            base_url=base_url,
            agent=agent,
            environment=environment,
            enabled=enabled,
            release=release,
            debug=debug,
        )
        new = SDK(
            settings,
            sample_rate=sample_rate,
            mask=mask,
            flush_interval=flush_interval,
            flush_at=flush_at,
            max_queue_size=max_queue_size,
            timeout=timeout,
        )
    except Exception as exc:
        logger.warning("Caudals: init failed, tracing is off: %s", exc)
        new = SDK(resolve_settings(enabled=False))
    with _lock:
        old, _sdk, _initialized = _sdk, new, True
    if old is not None and old is not new:
        old.shutdown(timeout=2.0)
    if instrument:
        try:
            from .integrations import instrument as _instrument

            _instrument(None if instrument is True else list(instrument))  # type: ignore[arg-type]
        except Exception as exc:
            logger.warning("Caudals: auto-instrumentation failed: %s", exc)
    return new


def flush(timeout: Optional[float] = None) -> bool:
    """Send every queued event now. Returns True when nothing is left. Never raises."""
    return get_sdk().flush(timeout)


def shutdown(timeout: Optional[float] = 5.0) -> None:
    """Flush and stop sending. Never raises."""
    sdk = _sdk
    if sdk is not None:
        sdk.shutdown(timeout)


def stats() -> Dict[str, int]:
    """Counts of queued, sent, dropped, failed and rejected events."""
    return get_sdk().stats()


def is_initialized() -> bool:
    return _initialized


def _reset_for_tests() -> None:
    global _sdk, _initialized
    with _lock:
        old, _sdk, _initialized = _sdk, None, False
    if old is not None:
        old.shutdown(timeout=1.0)
