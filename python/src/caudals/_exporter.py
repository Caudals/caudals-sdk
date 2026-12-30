"""Batches events and sends them to ``POST /v1/ingest`` on a background
thread: every second or every 100 events, at most 10,000 events
in memory (the oldest are dropped and counted), and on process exit."""

from __future__ import annotations

import atexit
import collections
import os
import threading
import time
import weakref
from typing import Any, Deque, Dict, List, Optional

from . import _http
from ._log import logger, warn_once
from ._serialize import dumps
from ._version import SDK_NAME, __version__

MAX_EVENTS_PER_REQUEST = 1000
MAX_BYTES_PER_REQUEST = 4_500_000  # the API allows 5 MB after decompression


class Exporter:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        flush_interval: float = 1.0,
        flush_at: int = 100,
        max_queue_size: int = 10_000,
        timeout: float = 10.0,
    ) -> None:
        self.api_key = api_key
        self.url = base_url.rstrip("/") + "/v1/ingest"
        self.flush_interval = max(0.05, float(flush_interval))
        self.flush_at = max(1, int(flush_at))
        self.max_queue_size = max(1, int(max_queue_size))
        self.timeout = timeout
        self._sdk_json = _encoded({"name": SDK_NAME, "version": __version__})
        self._init_state()
        self._closed = False
        _exporters.add(self)
        if hasattr(os, "register_at_fork"):
            ref = weakref.ref(self)

            def _after_fork() -> None:
                exporter = ref()
                if exporter is not None:
                    exporter._init_state()

            os.register_at_fork(after_in_child=_after_fork)

    def _init_state(self) -> None:
        self._cond = threading.Condition()
        self._queue: Deque[Dict[str, Any]] = collections.deque()
        self._thread: Optional[threading.Thread] = None
        self._inflight = 0
        self._flushers = 0
        self._wake = False
        self._stopping = False
        self.sent = 0
        self.dropped = 0
        self.failed = 0
        self.rejected = 0

    # -- public -----------------------------------------------------------

    def enqueue(self, event: Dict[str, Any]) -> None:
        if self._closed:
            return
        with self._cond:
            if len(self._queue) >= self.max_queue_size:
                self._queue.popleft()
                self.dropped += 1
                if self.dropped == 1 or self.dropped % 1000 == 0:
                    logger.warning(
                        "Caudals: the event queue is full (%d); dropped %d events so far",
                        self.max_queue_size,
                        self.dropped,
                    )
            self._queue.append(event)
            if len(self._queue) >= self.flush_at:
                self._wake = True
                self._cond.notify_all()
            self._ensure_thread()

    def flush(self, timeout: Optional[float] = None) -> bool:
        """Send everything queued. Returns True when the queue is empty and no
        request is in flight before ``timeout`` seconds."""
        deadline = None if timeout is None else time.monotonic() + timeout
        thread = self._thread
        if thread is None or not thread.is_alive():
            self._drain(deadline)
            return self.pending() == 0
        with self._cond:
            self._wake = True
            self._flushers += 1  # the worker sends without waiting while a flush runs
            self._cond.notify_all()
            try:
                while self._queue or self._inflight:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return False
                    self._cond.wait(timeout=0.05 if remaining is None else min(0.05, remaining))
                    if not self._thread or not self._thread.is_alive():
                        break
            finally:
                self._flushers -= 1
        if self._queue:
            self._drain(deadline)
        return self.pending() == 0

    def shutdown(self, timeout: Optional[float] = 5.0) -> None:
        if self._closed:
            return
        try:
            if not self.flush(timeout):
                logger.warning("Caudals: stopped with %d events not sent", self.pending())
        finally:
            self._closed = True
            with self._cond:
                self._stopping = True
                self._cond.notify_all()
            _exporters.discard(self)

    def pending(self) -> int:
        with self._cond:
            return len(self._queue) + self._inflight

    def stats(self) -> Dict[str, int]:
        with self._cond:
            return {
                "queued": len(self._queue),
                "sent": self.sent,
                "dropped": self.dropped,
                "failed": self.failed,
                "rejected": self.rejected,
            }

    # -- worker -----------------------------------------------------------

    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        try:
            thread = threading.Thread(target=self._run, name="caudals-exporter", daemon=True)
            thread.start()
            self._thread = thread
        except RuntimeError:  # interpreter shutting down
            self._thread = None

    def _run(self) -> None:
        while True:
            with self._cond:
                if not self._queue and not self._stopping:
                    self._cond.wait(timeout=self.flush_interval)
                elif (
                    not self._wake
                    and not self._flushers
                    and len(self._queue) < self.flush_at
                    and not self._stopping
                ):
                    self._cond.wait(timeout=self.flush_interval)
                self._wake = False
                if self._stopping and not self._queue:
                    return
                batch = self._take(MAX_EVENTS_PER_REQUEST)
                self._inflight += len(batch)
            try:
                if batch:
                    self._send(batch)
            except Exception as exc:  # never let the thread die
                logger.warning("Caudals: sending events failed: %s", exc)
            finally:
                with self._cond:
                    self._inflight -= len(batch)
                    self._cond.notify_all()

    def _take(self, limit: int) -> List[Dict[str, Any]]:
        batch = []
        while self._queue and len(batch) < limit:
            batch.append(self._queue.popleft())
        return batch

    def _drain(self, deadline: Optional[float]) -> None:
        while True:
            if deadline is not None and time.monotonic() > deadline:
                return
            with self._cond:
                batch = self._take(MAX_EVENTS_PER_REQUEST)
                self._inflight += len(batch)
            if not batch:
                return
            try:
                self._send(batch)
            except Exception as exc:
                logger.warning("Caudals: sending events failed: %s", exc)
            finally:
                with self._cond:
                    self._inflight -= len(batch)
                    self._cond.notify_all()

    # -- sending ----------------------------------------------------------

    def _send(self, batch: List[Dict[str, Any]]) -> None:
        parts: List[bytes] = []
        size = 0
        for event in batch:
            try:
                data = _encoded(event)
            except Exception as exc:
                logger.warning("Caudals: dropped an event that is not JSON: %s", exc)
                self.failed += 1
                continue
            if len(data) > MAX_BYTES_PER_REQUEST:
                logger.warning("Caudals: dropped a %s event larger than 4.5 MB", event.get("type"))
                self.failed += 1
                continue
            if parts and size + len(data) > MAX_BYTES_PER_REQUEST:
                self._post(parts)
                parts, size = [], 0
            parts.append(data)
            size += len(data) + 1
        if parts:
            self._post(parts)

    def _post(self, parts: List[bytes]) -> None:
        body = b'{"sdk":%s,"events":[%s]}' % (self._sdk_json, b",".join(parts))
        data, headers = _http.encode_json(body)
        headers.update(
            {
                "Authorization": "Bearer " + self.api_key,
                "Accept": "application/json",
                "User-Agent": _http.USER_AGENT,
            }
        )
        try:
            resp = _http.send(
                lambda: _http.request("POST", self.url, headers=headers, body=data, timeout=self.timeout)
            )
        except _http.TransportError as exc:
            self.failed += len(parts)
            logger.warning("Caudals: could not reach %s, dropped %d events: %s", self.url, len(parts), exc)
            return
        if resp.ok:
            self.sent += len(parts)
            self._report_rejections(resp)
            return
        if resp.status == 413 and len(parts) > 1:
            half = len(parts) // 2
            self._post(parts[:half])
            self._post(parts[half:])
            return
        self.failed += len(parts)
        message = _error_message(resp)
        if resp.status in (401, 403):
            warn_once(
                "ingest-auth-%d" % resp.status,
                "Caudals rejected the API key (%d %s). Events are dropped until it is fixed.",
                resp.status,
                message,
            )
        else:
            logger.warning(
                "Caudals: ingest answered %d (%s), dropped %d events", resp.status, message, len(parts)
            )

    def _report_rejections(self, resp: _http.Response) -> None:
        try:
            payload = resp.json() or {}
        except Exception:
            return
        rejected = payload.get("rejected") or []
        if rejected:
            self.rejected += len(rejected)
            first = rejected[0]
            logger.warning(
                "Caudals rejected %d events; first: #%s %s %s",
                len(rejected),
                first.get("index"),
                first.get("code"),
                first.get("message"),
            )


def _encoded(value: Any) -> bytes:
    # Half of an emoji, as a text cut in the wrong place has, is not UTF-8.
    return dumps(value).encode("utf-8", errors="replace")


def _error_message(resp: _http.Response) -> str:
    try:
        payload = resp.json() or {}
        err = payload.get("error") or {}
        return "%s: %s" % (err.get("code"), err.get("message"))
    except Exception:
        return resp.body[:200].decode("utf-8", errors="replace")


_exporters: "weakref.WeakSet[Exporter]" = weakref.WeakSet()


@atexit.register
def _flush_at_exit() -> None:
    for exporter in list(_exporters):
        try:
            exporter.shutdown(timeout=5.0)
        except Exception:
            pass
