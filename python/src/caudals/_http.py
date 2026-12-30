"""HTTP on the standard library, with the API's retry policy:
retry 429, 5xx and network errors after 0.5 s, 1 s and 2 s, and never retry
another 4xx."""

from __future__ import annotations

import email.utils
import gzip
import http.client
import json
import os
import platform
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ._version import SDK_NAME, __version__

RETRY_DELAYS = (0.5, 1.0, 2.0)
MAX_RETRY_AFTER = 30.0
GZIP_THRESHOLD = 16 * 1024

USER_AGENT = "%s/%s (python %s; %s)" % (
    SDK_NAME,
    __version__,
    platform.python_version(),
    platform.system().lower() or "unknown",
)

# Tests replace this to avoid real waits.
sleep: Callable[[float], None] = time.sleep


class TransportError(Exception):
    """The request did not get an HTTP answer (DNS, refused, reset, timeout)."""


class Response:
    __slots__ = ("status", "headers", "body")

    def __init__(self, status: int, headers: Mapping[str, str], body: bytes) -> None:
        self.status = status
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.body = body

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def request_id(self) -> Optional[str]:
        return self.headers.get("x-request-id")

    def json(self) -> Any:
        if not self.body:
            return None
        return json.loads(self.body.decode("utf-8"))


_pool_lock = threading.Lock()
_pool: Dict[Tuple[str, str, int], List[http.client.HTTPConnection]] = {}
_ssl_ctx: Optional[ssl.SSLContext] = None


def _get_ssl_ctx() -> ssl.SSLContext:
    global _ssl_ctx
    if _ssl_ctx is None:
        _ssl_ctx = ssl.create_default_context()
    return _ssl_ctx


def _has_proxy(scheme: str) -> bool:
    return bool(
        os.environ.get(f"{scheme}_proxy")
        or os.environ.get(f"{scheme.upper()}_PROXY")
        or os.environ.get("all_proxy")
        or os.environ.get("ALL_PROXY")
    )


def _checkout(scheme: str, host: str, port: int, timeout: float) -> Tuple[http.client.HTTPConnection, bool]:
    key = (scheme, host, port)
    with _pool_lock:
        bucket = _pool.get(key)
        if bucket:
            conn = bucket.pop()
            conn.timeout = timeout
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(timeout)
                except OSError:
                    pass
            return conn, True
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout, context=_get_ssl_ctx()), False
    return http.client.HTTPConnection(host, port, timeout=timeout), False


def _checkin(scheme: str, host: str, port: int, conn: http.client.HTTPConnection) -> None:
    key = (scheme, host, port)
    with _pool_lock:
        bucket = _pool.setdefault(key, [])
        if len(bucket) < 8:
            bucket.append(conn)
            return
    try:
        conn.close()
    except Exception:
        pass


def _decode_body(headers: Mapping[str, str], body: bytes) -> bytes:
    if body and headers.get("content-encoding", "").lower() == "gzip":
        try:
            return gzip.decompress(body)
        except (OSError, EOFError, zlib.error) as err:
            raise TransportError("the answer arrived broken: %s" % err) from err
    return body


def _request_urllib(
    method: str,
    url: str,
    *,
    headers: Dict[str, str],
    body: Optional[bytes],
    timeout: float,
) -> Response:
    try:
        req = urllib.request.Request(url, data=body, method=method.upper())
        for key, value in headers.items():
            req.add_header(key, value)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return Response(resp.status, hdrs, _decode_body(hdrs, resp.read()))
    except urllib.error.HTTPError as err:
        try:
            data = err.read()
        except Exception:
            data = b""
        hdrs = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
        return Response(err.code, hdrs, _decode_body(hdrs, data))
    except (urllib.error.URLError, http.client.HTTPException, socket.timeout, ConnectionError, OSError, ValueError) as err:
        raise TransportError(str(getattr(err, "reason", err)) or type(err).__name__) from err


def request(
    method: str,
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: float = 10.0,
) -> Response:
    """One HTTP request with keep-alive connection pooling and gzip support.
    HTTP errors come back as a :class:`Response`; only a failure to get an answer raises :class:`TransportError`."""
    req_headers: Dict[str, str] = {"Accept-Encoding": "gzip"}
    if headers:
        req_headers.update(headers)
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname or _has_proxy(scheme):
        return _request_urllib(method, url, headers=req_headers, body=body, timeout=timeout)

    host = parsed.hostname
    try:
        given_port = parsed.port
    except ValueError as err:
        raise TransportError(str(err)) from err
    port = given_port or (443 if scheme == "https" else 80)
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"

    for attempt in range(2):
        conn, reused = _checkout(scheme, host, port, timeout)
        try:
            conn.request(method.upper(), target, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            status = resp.status
            if hdrs.get("connection", "").lower() == "close" or resp.will_close:
                conn.close()
            else:
                _checkin(scheme, host, port, conn)
            return Response(status, hdrs, _decode_body(hdrs, raw))
        except (http.client.HTTPException, socket.timeout, ConnectionError, OSError) as err:
            try:
                conn.close()
            except Exception:
                pass
            # A pooled keep-alive connection closed by the server while idle gets one clean retry on a fresh socket.
            if reused and attempt == 0:
                continue
            raise TransportError(str(err)) from err
    raise TransportError("connection failed")


def retry_after_seconds(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
        return max(0.0, when.timestamp() - time.time())
    except Exception:
        return None


def is_retryable(status: int) -> bool:
    return status == 429 or status >= 500


def send(
    do_request: Callable[[], Response],
    *,
    delays: Optional[tuple] = None,
    max_retry_after: float = MAX_RETRY_AFTER,
) -> Response:
    """Run ``do_request`` with the retry policy. Returns the last response, or
    raises :class:`TransportError` when the last attempt had no answer."""
    delays = RETRY_DELAYS if delays is None else delays
    attempt = 0
    while True:
        try:
            resp = do_request()
        except TransportError:
            if attempt >= len(delays):
                raise
            sleep(delays[attempt])
            attempt += 1
            continue
        if not is_retryable(resp.status) or attempt >= len(delays):
            return resp
        wait = delays[attempt]
        asked = retry_after_seconds(resp.headers.get("retry-after"))
        if asked is not None:
            wait = max(wait, min(asked, max_retry_after))
        sleep(wait)
        attempt += 1


def encode_json(payload: Any, *, gzip_threshold: int = GZIP_THRESHOLD) -> tuple:
    """JSON-encode ``payload`` and gzip it when large. Returns (body, headers)."""
    raw = payload if isinstance(payload, bytes) else json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), default=str
    ).encode("utf-8", errors="replace")  # half of an emoji is not UTF-8
    headers = {"Content-Type": "application/json"}
    if len(raw) > gzip_threshold:
        headers["Content-Encoding"] = "gzip"
        return gzip.compress(raw, compresslevel=1), headers
    return raw, headers
