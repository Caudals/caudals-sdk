"""Functions that return before their work is done: generators, coroutines,
futures, streams of libraries and HTTP responses."""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import inspect
import json
import os
import subprocess
import sys

import pytest

import caudals
from conftest import VALID_KEY, flush_and_get


class Response:
    """As requests writes it."""

    def __init__(self, body=b"", status=200, read=True):
        self.status_code = status
        self.headers = {"Set-Cookie": "session=secret"}
        self.request = Request()
        self._content = body if read else False
        self.reads = 0

    @property
    def text(self):
        self.reads += 1
        return (self._content or b"streamed").decode()


class Request:
    method = "POST"
    url = "https://api.example/answers"
    headers = {"Authorization": "Bearer secret"}


class ModelStream:
    """As the libraries of the models write it: one object, read once."""

    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.response = Response()

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.chunks)


def chunk(text):
    return {"choices": [{"delta": {"content": text}}]}


def one_trace(api):
    traces = flush_and_get(api, "trace")
    assert len(traces) == 1
    assert "secret" not in json.dumps(api.ingested())
    return traces[0]


def test_a_generator_that_a_function_returns_is_traced_until_its_end(api, sdk):
    def parts():
        yield "Feeling "
        with caudals.span(name="inside"):
            pass
        yield "fine"

    @caudals.trace
    def answer():
        return parts()

    stream = answer()
    assert inspect.isgenerator(stream) and stream.__name__ == "parts"
    assert next(stream) == "Feeling "
    assert flush_and_get(api, "trace") == []
    assert list(stream) == ["fine"]
    trace = one_trace(api)
    assert trace["output"] == "Feeling fine"
    assert api.ingested("span")[0]["trace_id"] == trace["id"]


def test_a_generator_keeps_send_throw_and_its_return(api, sdk):
    def parts():
        got = yield "a"
        try:
            yield got
        except KeyError:
            yield "caught"
        return "end"

    stream = caudals.trace(lambda: parts())()
    assert (next(stream), stream.send("b"), stream.throw(KeyError())) == ("a", "b", "caught")
    with pytest.raises(StopIteration) as stop:
        next(stream)
    assert stop.value.value == "end"
    assert one_trace(api)["output"] == "abcaught"


def test_a_generator_that_breaks_and_one_that_nobody_reads(api, sdk):
    def parts():
        yield "a"
        raise ValueError("cut")

    answer = caudals.trace(lambda: parts())
    with pytest.raises(ValueError):
        list(answer())
    assert one_trace(api)["error"] == {"type": "ValueError", "message": "cut"}

    api.reset()
    answer()
    gc.collect()
    trace = one_trace(api)
    assert trace["status"] == "ok" and "output" not in trace

    api.reset()
    stream = answer()
    next(stream)
    del stream
    gc.collect()
    assert one_trace(api)["output"] == "a"


async def test_an_async_generator_and_a_coroutine(api, sdk):
    async def parts():
        yield "a"
        yield "b"

    async def slow():
        await asyncio.sleep(0)
        with caudals.span(name="inside"):
            return "done"

    async def broken():
        raise ValueError("cut")

    assert [p async for p in caudals.trace(lambda: parts())()] == ["a", "b"]
    assert one_trace(api)["output"] == "ab"

    api.reset()
    waiting = caudals.trace(lambda: slow())()
    assert inspect.iscoroutine(waiting)
    assert await waiting == "done"
    trace = one_trace(api)
    assert trace["output"] == "done"
    assert api.ingested("span")[0]["trace_id"] == trace["id"]

    api.reset()
    with pytest.raises(ValueError):
        await caudals.trace(lambda: broken())()
    assert one_trace(api)["error"]["message"] == "cut"

    # A coroutine that gives a generator.
    api.reset()

    @caudals.trace
    async def later():
        return parts()

    assert [p async for p in await later()] == ["a", "b"]
    assert one_trace(api)["output"] == "ab"


async def test_a_task_and_a_future_come_back_as_they_are(api, sdk):
    async def slow():
        return "done"

    made = []

    @caudals.trace
    def start():
        made.append(asyncio.ensure_future(slow()))
        return made[0]

    task = start()
    assert task is made[0]
    assert await task == "done"
    await asyncio.sleep(0)
    assert one_trace(api)["output"] == "done"

    api.reset()
    with concurrent.futures.ThreadPoolExecutor() as pool:
        future = caudals.trace(lambda: pool.submit(int, "x"))()
        with pytest.raises(ValueError):
            future.result()
    assert one_trace(api)["error"]["type"] == "ValueError"


def test_the_stream_of_a_library_comes_back_unread_and_leaves_no_insides(api, sdk):
    stream = ModelStream([chunk("a"), chunk("b")])
    assert caudals.trace(lambda: stream)() is stream
    assert len(list(stream)) == 2
    assert "output" not in one_trace(api)


def test_a_response_gives_its_body_and_never_its_headers(api, sdk):
    answer = caudals.trace(lambda response: response)
    answer(Response(b'{"text": "Friday"}'))
    trace = one_trace(api)
    assert trace["output"] == {"text": "Friday"}
    assert trace["input"] == {"response": {"status": 200}}

    api.reset()
    unread = Response(read=False, status=202)
    assert answer(unread) is unread
    assert unread.reads == 0
    assert one_trace(api)["output"] == {"status": 202}

    api.reset()
    caudals.trace(lambda: {"stream": ModelStream([]), "request": Request(), "ok": True})()
    assert one_trace(api)["output"] == {"stream": "[stream]", "request": {"method": "POST", "url": "https://api.example/answers"}, "ok": True}


def test_the_whole_text_of_a_long_stream(api, sdk):
    @caudals.trace
    def words():
        for i in range(3000):
            yield "%d " % i

    list(words())
    output = one_trace(api)["output"]
    assert output.startswith("0 1 2 ") and output.endswith("2998 2999 ")


def test_a_stream_of_chunks_gives_their_text_and_one_of_data_its_first_thousand(api, sdk):
    @caudals.trace
    def stream(chunks):
        yield from chunks

    for chunks, output in [
        ([chunk("Fri"), chunk("day"), {"choices": []}], "Friday"),
        ([{"type": "message_start"}, {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Friday"}}], "Friday"),
        ([{"type": "response.created"}, {"type": "response.output_text.delta", "delta": "Friday"}], "Friday"),
        (["Días".encode()[:2], "Días".encode()[2:]], "Días"),
        ([b"\xff\xfe\x00"], "[3 bytes]"),
        ([{"day": 1}, {"day": 2}], [{"day": 1}, {"day": 2}]),
    ]:
        api.reset()
        assert list(stream(chunks)) == chunks
        assert one_trace(api)["output"] == output
    api.reset()
    list(stream([{"n": i} for i in range(1500)]))
    assert len(one_trace(api)["output"]) == 1000


def test_a_program_that_ends_sends_what_nobody_read(api):
    code = "\n".join(
        [
            "import caudals",
            "def parts():",
            "    yield 'one '",
            "    yield 'two'",
            "stream = caudals.trace(lambda: parts(), name='f')()",
            "next(stream)",
        ]
    )
    env = {"CAUDALS_API_KEY": VALID_KEY, "CAUDALS_BASE_URL": api.url, "CAUDALS_AGENT": "patient-agent"}
    proc = subprocess.run([sys.executable, "-c", code], env={**os.environ, **env}, capture_output=True, text=True, timeout=60)
    assert (proc.returncode, proc.stderr) == (0, "")
    assert [t["output"] for t in api.ingested("trace")] == ["one "]
