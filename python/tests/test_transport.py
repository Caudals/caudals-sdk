from __future__ import annotations

import gzip
import json
import socket
import threading
import time

import pytest

import caudals
from caudals import _exporter, _http, _version
from caudals._exporter import Exporter
from conftest import VALID_KEY, flush_and_get, wait_until


def event(i, size=0):
    return {"type": "feedback", "id": "fb-%05d" % i, "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736", "comment": "x" * size}


def test_envelope_headers_and_ids(api, sdk):
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    flush_and_get(api)
    call = api.calls("/v1/ingest")[0]
    assert call.headers["authorization"] == "Bearer " + VALID_KEY
    assert call.headers["content-type"] == "application/json"
    assert call.body["sdk"] == {"name": "caudals-python", "version": _version.__version__}
    assert call.headers["user-agent"].startswith("caudals-python/")


def test_flushes_on_the_interval_without_an_explicit_flush(api, sdk):
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    assert wait_until(lambda: len(api.ingested("feedback")) == 1, timeout=3.0)


def test_flushes_every_100_events(api):
    exporter = Exporter(api_key=VALID_KEY, base_url=api.url, flush_interval=60.0, flush_at=100)
    for i in range(99):
        exporter.enqueue(event(i))
    time.sleep(0.2)
    assert api.calls("/v1/ingest") == []
    exporter.enqueue(event(99))
    assert wait_until(lambda: len(api.ingested()) == 100)
    exporter.shutdown(2.0)


def test_large_backlogs_go_in_requests_of_at_most_1000_events(api):
    exporter = Exporter(api_key=VALID_KEY, base_url=api.url, flush_interval=60.0, flush_at=5000, max_queue_size=5000)
    for i in range(2500):
        exporter.enqueue(event(i))
    assert exporter.flush(10.0)
    sizes = [len(batch) for batch in api.ingest_batches()]
    assert sum(sizes) == 2500 and max(sizes) <= 1000
    exporter.shutdown(1.0)


def test_queue_holds_at_most_max_events_and_drops_the_oldest(api):
    exporter = Exporter(api_key=VALID_KEY, base_url=api.url, flush_interval=60.0, flush_at=10_000, max_queue_size=10)
    for i in range(15):
        exporter.enqueue(event(i))
    assert exporter.stats()["dropped"] == 5
    assert exporter.stats()["queued"] == 10
    exporter.flush(5.0)
    assert [e["id"] for e in api.ingested()] == ["fb-%05d" % i for i in range(5, 15)]
    exporter.shutdown(1.0)


def test_default_queue_cap_is_10000():
    assert Exporter(api_key=VALID_KEY, base_url="http://127.0.0.1:9").max_queue_size == 10_000


def test_large_batches_are_gzipped(api):
    exporter = Exporter(api_key=VALID_KEY, base_url=api.url, flush_interval=60.0)
    for i in range(20):
        exporter.enqueue(event(i, size=2000))
    exporter.flush(5.0)
    call = api.calls("/v1/ingest")[0]
    assert call.gzipped and call.headers["content-encoding"] == "gzip"
    assert len(json.loads(gzip.decompress(call.raw))["events"]) == 20
    assert len(api.ingested()) == 20
    exporter.shutdown(1.0)


def test_small_batches_are_not_gzipped(api, sdk):
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    flush_and_get(api)
    assert not api.calls("/v1/ingest")[0].gzipped


def test_retries_5xx_with_backoff_and_same_ids(api, sdk, sleeps):
    api.fail("/v1/ingest", 503, times=2)
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    flush_and_get(api)
    calls = api.calls("/v1/ingest")
    assert len(calls) == 3
    assert sleeps[:2] == [0.5, 1.0]
    ids = [c.body["events"][0]["id"] for c in calls]
    assert len(set(ids)) == 1
    assert len(api.ingested("feedback")) == 1


def test_retries_429_honouring_retry_after(api, sdk, sleeps):
    api.fail("/v1/ingest", 429, retry_after="3")
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    flush_and_get(api)
    assert sleeps[0] == 3.0
    assert len(api.ingested("feedback")) == 1


def test_gives_up_after_three_retries(api, sdk, sleeps):
    api.fail("/v1/ingest", 500, times=4)
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    caudals.flush(5.0)
    assert len(api.calls("/v1/ingest")) == 4
    assert sleeps[:3] == [0.5, 1.0, 2.0]
    assert caudals.stats()["failed"] == 1


def test_never_retries_other_4xx(api, sdk, sleeps):
    api.fail("/v1/ingest", 400)
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    caudals.flush(5.0)
    assert len(api.calls("/v1/ingest")) == 1
    assert sleeps == []
    assert caudals.stats()["failed"] == 1


def test_network_errors_are_retried_then_dropped(sleeps):
    exporter = Exporter(api_key=VALID_KEY, base_url="http://127.0.0.1:9", flush_interval=60.0, timeout=0.5)
    exporter.enqueue(event(1))
    exporter.flush(5.0)
    assert sleeps[:3] == [0.5, 1.0, 2.0]
    assert exporter.stats()["failed"] == 1


def test_413_splits_the_batch(api):
    exporter = Exporter(api_key=VALID_KEY, base_url=api.url, flush_interval=60.0)
    for i in range(10):
        exporter.enqueue(event(i))
    api.fail("/v1/ingest", 413)
    exporter.flush(5.0)
    assert len(api.ingested()) == 10
    assert [len(b) for b in api.ingest_batches()] == [10, 5, 5]
    exporter.shutdown(1.0)


def test_rejected_events_are_counted(api, sdk):
    from caudals import _sdk

    _sdk.get_sdk().emit({"type": "span", "id": "00f067aa0ba902b7", "kind": "llm", "name": "x", "started_at": "2026-12-19T09:12:03.180Z"})
    caudals.flush(5.0)
    assert caudals.stats()["rejected"] == 1


def test_unauthenticated_is_not_retried(api, sleeps):
    caudals.init(api_key="caudals_sk_live_wrong", base_url=api.url, agent="patient-agent", instrument=False)
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    caudals.flush(5.0)
    assert len(api.calls("/v1/ingest")) == 1
    assert sleeps == []


def test_events_above_the_size_cap_are_dropped_not_sent(api):
    exporter = Exporter(api_key=VALID_KEY, base_url=api.url, flush_interval=60.0)
    exporter.enqueue({"type": "feedback", "id": "huge", "trace_id": "t", "comment": "x" * (_exporter.MAX_BYTES_PER_REQUEST + 10)})
    exporter.enqueue(event(1))
    exporter.flush(5.0)
    assert [e["id"] for e in api.ingested()] == ["fb-00001"]
    exporter.shutdown(1.0)


def test_shutdown_flushes(api, sdk):
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1)
    caudals.shutdown(5.0)
    assert len(api.ingested("feedback")) == 1


def test_half_an_emoji_does_not_lose_the_events_around_it(api, sdk):
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=1, comment="cut \ud83d")
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=0, comment="whole")
    flush_and_get(api)
    assert [e["comment"] for e in api.ingested("feedback")] == ["cut ?", "whole"]


def test_requests_stay_under_the_limit_in_bytes(api):
    exporter = Exporter(api_key=VALID_KEY, base_url=api.url, flush_interval=60.0)
    for i in range(4):
        exporter.enqueue({**event(i), "comment": "語" * 700_000})  # 2.1 MB each
    assert exporter.flush(10.0)
    assert exporter.stats()["sent"] == 4
    assert [len(b) for b in api.ingest_batches()] == [2, 2]
    exporter.shutdown(1.0)


def test_says_what_was_not_sent_when_it_stops(caplog, monkeypatch):
    monkeypatch.setattr(_http, "request", lambda *args, **kwargs: time.sleep(0.3) or _http.Response(200, {}, b""))
    exporter = Exporter(api_key=VALID_KEY, base_url="http://127.0.0.1:9", flush_interval=60.0)
    exporter.enqueue(event(1))
    exporter.shutdown(0.05)
    assert "stopped with 1 events not sent" in caplog.text


def answers_with(raw):
    """The address of a server that says something that is not HTTP as it should be."""
    server = socket.create_server(("127.0.0.1", 0))

    def talk():
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn:
                conn.recv(65536)
                conn.sendall(raw)

    threading.Thread(target=talk, daemon=True).start()
    return server, "127.0.0.1:%d" % server.getsockname()[1]


@pytest.mark.parametrize(
    "raw",
    [
        b"not http at all\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\nshort",
        b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 5\r\nConnection: close\r\n\r\nplain",
        b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 12\r\nConnection: close\r\n\r\n" + gzip.compress(b"hello")[:12],
    ],
)
@pytest.mark.parametrize("proxied", [False, True])
def test_a_broken_answer_is_a_connection_error(raw, proxied, monkeypatch):
    server, address = answers_with(raw)
    try:
        base_url = "http://" + address
        if proxied:
            monkeypatch.setenv("http_proxy", base_url)
            monkeypatch.setenv("no_proxy", "")
            base_url = "http://api.caudals.test"
        with pytest.raises(caudals.CaudalsError, match="Could not reach"):
            caudals.Client(api_key=VALID_KEY, base_url=base_url).me()
    finally:
        server.close()


@pytest.mark.parametrize("address", ["api.caudals.com", "http://127.0.0.1:port"])
def test_a_wrong_address_is_a_connection_error(address):
    with pytest.raises(caudals.CaudalsError, match="Could not reach"):
        caudals.Client(api_key=VALID_KEY, base_url=address).me()
