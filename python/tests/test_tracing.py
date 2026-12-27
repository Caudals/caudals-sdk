from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import re
import threading

import pytest

import caudals
from caudals import _serialize
from conftest import flush_and_get
from mock_api import TESTDATA, VALID_KEY


def by_name(events, name):
    found = [e for e in events if e.get("name") == name]
    assert found, "no event named %r in %r" % (name, [e.get("name") for e in events])
    return found[0]


def test_trace_decorator_opens_a_trace_without_root_span(api, sdk):
    @caudals.trace
    def answer(question):
        return "Feeling dizzy is common."

    assert answer("I get dizzy") == "Feeling dizzy is common."
    traces = flush_and_get(api, "trace")
    assert len(traces) == 1
    trace = traces[0]
    assert re.fullmatch(r"[0-9a-f]{32}", trace["id"])
    assert trace["agent"] == "patient-agent"
    assert trace["environment"] == "production"
    assert trace["name"] == "answer"
    assert trace["input"] == {"question": "I get dizzy"}
    assert trace["output"] == "Feeling dizzy is common."
    assert trace["status"] == "ok"
    assert trace["started_at"].endswith("Z") and trace["ended_at"] >= trace["started_at"]
    assert api.ingested("span") == []


def test_nested_trace_and_span_build_the_tree(api, sdk):
    @caudals.trace(name="lookup", kind="tool")
    def lookup(term):
        with caudals.span(kind="retrieval", name="search") as s:
            s.set_retrieval(query=term, documents=[{"id": "d1", "content": "Dizziness guide", "score": 0.8}])
        return ["d1"]

    @caudals.trace(name="turn")
    def turn(question):
        lookup(question)
        return "ok"

    turn("dizzy")
    spans = flush_and_get(api, "span")
    trace = api.ingested("trace")[0]
    tool = by_name(spans, "lookup")
    search = by_name(spans, "search")
    assert tool["kind"] == "tool" and "parent_id" not in tool
    assert search["kind"] == "retrieval" and search["parent_id"] == tool["id"]
    assert {s["trace_id"] for s in spans} == {trace["id"]}
    assert re.fullmatch(r"[0-9a-f]{16}", tool["id"])
    assert search["retrieval"] == {"query": "dizzy", "documents": [{"id": "d1", "content": "Dizziness guide", "score": 0.8}]}


def test_span_without_trace_opens_an_implicit_trace(api, sdk):
    with caudals.span(kind="llm", name="chat", input=[{"role": "user", "content": "hi"}]) as s:
        s.set_output({"role": "assistant", "content": "hello"})
        s.set_model("gpt-5-mini", "openai", {"temperature": 0.2})
        s.set_usage(input_tokens=10, output_tokens=3)
    events = flush_and_get(api)
    trace = [e for e in events if e["type"] == "trace"][0]
    span = [e for e in events if e["type"] == "span"][0]
    assert span["trace_id"] == trace["id"]
    assert "parent_id" not in span
    assert trace["name"] == "chat"
    assert trace["input"] == [{"role": "user", "content": "hi"}]
    assert trace["output"] == {"role": "assistant", "content": "hello"}
    assert span["model"] == {"provider": "openai", "name": "gpt-5-mini", "parameters": {"temperature": 0.2}}
    assert span["usage"] == {"input_tokens": 10, "output_tokens": 3}


def test_errors_are_recorded_and_reraised(api, sdk):
    @caudals.trace
    def broken():
        raise ValueError("no slots")

    with pytest.raises(ValueError):
        broken()
    trace = flush_and_get(api, "trace")[0]
    assert trace["status"] == "error"
    assert trace["error"] == {"type": "ValueError", "message": "no slots"}


async def test_async_functions_and_gather_keep_their_parents(api, sdk):
    @caudals.trace(kind="tool")
    async def tool(n):
        await asyncio.sleep(0.01)
        with caudals.span(name="inner-%d" % n):
            await asyncio.sleep(0)
        return n

    @caudals.trace
    async def agent():
        return sum(await asyncio.gather(tool(1), tool(2), tool(3)))

    assert await agent() == 6
    spans = flush_and_get(api, "span")
    for n in (1, 2, 3):
        inner = by_name(spans, "inner-%d" % n)
        parent = [s for s in spans if s["id"] == inner["parent_id"]][0]
        assert parent["name"] == "tool"
        assert parent["input"] == {"n": n}
        assert parent["output"] == n
    assert len(api.ingested("trace")) == 1


def test_generators_are_traced_until_exhausted(api, sdk):
    @caudals.trace
    def stream():
        yield "Feeling "
        with caudals.span(name="inside-generator"):
            pass
        yield "fine"

    assert "".join(stream()) == "Feeling fine"
    events = flush_and_get(api)
    trace = [e for e in events if e["type"] == "trace"][0]
    assert trace["output"] == "Feeling fine"
    inner = [e for e in events if e["type"] == "span"][0]
    assert inner["trace_id"] == trace["id"]


async def test_async_generators(api, sdk):
    @caudals.trace
    async def stream():
        for part in ("a", "b"):
            yield part

    assert [p async for p in stream()] == ["a", "b"]
    assert flush_and_get(api, "trace")[0]["output"] == "ab"


def test_context_crosses_threads_with_copy_context(api, sdk):
    seen = {}

    @caudals.trace
    def parent():
        ctx = contextvars.copy_context()
        worker = threading.Thread(target=ctx.run, args=(child,))
        worker.start()
        worker.join()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pool.submit(contextvars.copy_context().run, child).result()
        seen["parent"] = caudals.get_current_trace_id()

    def child():
        seen.setdefault("children", []).append(caudals.get_current_trace_id())
        with caudals.span(name="child"):
            pass

    parent()
    assert seen["children"] == [seen["parent"], seen["parent"]]
    spans = flush_and_get(api, "span")
    assert {s["trace_id"] for s in spans} == {seen["parent"]}


def test_session_groups_traces_and_is_sent_once(api, sdk):
    @caudals.trace
    def turn(text):
        return text

    with caudals.session("conv-2041", user_id="patient-77"):
        turn("one")
        turn("two")
    with caudals.session("conv-2041", user_id="patient-77"):
        turn("three")
    events = flush_and_get(api)
    sessions = [e for e in events if e["type"] == "session"]
    traces = [e for e in events if e["type"] == "trace"]
    assert len(sessions) == 1 and sessions[0]["id"] == "conv-2041" and sessions[0]["agent"] == "patient-agent"
    assert [t["session_id"] for t in traces] == ["conv-2041"] * 3
    assert {t["user_id"] for t in traces} == {"patient-77"}


def test_trace_as_context_manager_and_updates(api, sdk):
    with caudals.trace("booking", metadata={"channel": "web"}, tags=["beta"]) as t:
        caudals.update_current_trace(input={"text": "book"}, metadata={"clinic": "north"})
        with caudals.span(kind="tool", name="book") as s:
            s.set_tool("book_consultation", call_id="call_1", arguments={"slot": "9:00"}, result={"ok": True})
            caudals.update_current_span(attributes={"attempt": 1})
        t.set_output("Booked")
    events = flush_and_get(api)
    trace = [e for e in events if e["type"] == "trace"][0]
    span = [e for e in events if e["type"] == "span"][0]
    assert trace["metadata"] == {"channel": "web", "clinic": "north"}
    assert trace["tags"] == ["beta"]
    assert trace["input"] == {"text": "book"} and trace["output"] == "Booked"
    assert span["tool"] == {"name": "book_consultation", "call_id": "call_1", "arguments": {"slot": "9:00"}, "result": {"ok": True}}
    assert span["attributes"] == {"attempt": 1}


def test_handoff_spans(api, sdk):
    with caudals.trace("multi-agent"):
        with caudals.span(kind="agent", name="triage") as triage:
            triage.set_agent("triage", handoff_to="booking")
            with caudals.span(kind="handoff", name="triage -> booking") as h:
                h.set_agent("triage", handoff_to="booking")
        with caudals.span(kind="agent", name="booking") as booking:
            booking.set_agent("booking")
    spans = flush_and_get(api, "span")
    assert by_name(spans, "triage")["agent"] == {"name": "triage", "handoff_to": "booking"}
    assert by_name(spans, "triage -> booking")["kind"] == "handoff"
    assert by_name(spans, "booking")["agent"] == {"name": "booking"}


def test_sample_rate_zero_sends_no_traces_but_feedback(api):
    caudals.init(api_key="caudals_sk_test_x", base_url=api.url, agent="patient-agent", sample_rate=0.0, instrument=False)

    @caudals.trace
    def turn():
        with caudals.span(name="inner"):
            return caudals.get_current_trace_id()

    trace_id = turn()
    assert trace_id
    caudals.feedback(trace_id, score=1)
    events = flush_and_get(api)
    assert [e["type"] for e in events] == ["feedback"]


def test_sample_rate_is_per_trace(api):
    caudals.init(api_key="caudals_sk_test_x", base_url=api.url, agent="patient-agent", sample_rate=0.5, instrument=False)
    for _ in range(200):
        with caudals.trace("t"):
            with caudals.span(name="s"):
                pass
    events = flush_and_get(api)
    traces = {e["id"] for e in events if e["type"] == "trace"}
    spans = [e for e in events if e["type"] == "span"]
    assert 40 < len(traces) < 160
    assert {s["trace_id"] for s in spans} == traces


def test_mask_applies_everywhere_and_failure_is_safe(api):
    def mask(value):
        if isinstance(value, str):
            if "boom" in value:
                raise RuntimeError("mask bug")
            return value.replace("Ana López", "[name]")
        if isinstance(value, dict):  # mask gets whole values: walk them
            return {k: mask(v) for k, v in value.items()}
        if isinstance(value, list):
            return [mask(v) for v in value]
        return value

    caudals.init(api_key="caudals_sk_test_x", base_url=api.url, agent="patient-agent", mask=mask, instrument=False)
    with caudals.trace("t", input="I am Ana López", metadata={"who": "Ana López"}):
        with caudals.span(kind="tool", name="lookup") as s:
            s.set_tool("lookup", arguments="Ana López", result="boom")
            s.set_attribute("patient", "Ana López")
        with caudals.span(kind="retrieval", name="r") as r:
            r.set_retrieval(query="Ana López", documents=["Ana López record"])
    events = flush_and_get(api)
    trace = [e for e in events if e["type"] == "trace"][0]
    tool = [e for e in events if e.get("name") == "lookup"][0]
    retrieval = [e for e in events if e.get("name") == "r"][0]
    assert trace["input"] == "I am [name]"
    assert trace["metadata"] == {"who": "[name]"}
    assert tool["tool"]["arguments"] == "[name]"
    assert tool["tool"]["result"] == "[masking failed]"
    assert tool["attributes"] == {"patient": "[name]"}
    assert retrieval["retrieval"] == {"query": "[name]", "documents": [{"content": "[name] record"}]}


def test_disabled_sends_nothing_and_code_still_runs(api, monkeypatch):
    monkeypatch.setenv("CAUDALS_ENABLED", "false")
    caudals.init(api_key="caudals_sk_test_x", base_url=api.url, agent="patient-agent", instrument=False)

    @caudals.trace
    def turn(x):
        with caudals.span(name="s") as s:
            s.set_output(x)
        return x * 2

    assert turn(2) == 4
    caudals.feedback("4bf92f3577b34da6a3ce929d0e0e4736", score=0)
    assert caudals.flush(1.0)
    assert api.calls("/v1/ingest") == []


def test_no_agent_means_no_traces(api):
    caudals.init(api_key="caudals_sk_test_x", base_url=api.url, instrument=False)
    with caudals.trace("t"):
        pass
    assert caudals.flush(1.0)
    assert api.ingested("trace") == []


def test_never_raises_into_the_app(api):
    caudals.init(api_key="caudals_sk_test_x", base_url="http://127.0.0.1:9", agent="patient-agent", instrument=False)

    class Weird:
        def __repr__(self):
            raise RuntimeError("cannot repr")

    @caudals.trace
    def turn(value):
        return value

    weird = Weird()
    assert turn(weird) is weird
    assert caudals.flush(5.0) in (True, False)
    caudals.feedback(None, score="not a number")
    caudals.shutdown(1.0)


def test_long_strings_are_truncated(api, sdk):
    text = "x" * (_serialize.MAX_STRING_BYTES + 100)
    with caudals.trace("t", input=text):
        pass
    trace = flush_and_get(api, "trace")[0]
    assert trace["input"].endswith(_serialize.TRUNCATION_MARK)
    assert len(trace["input"].encode("utf-8")) <= _serialize.MAX_STRING_BYTES + len(_serialize.TRUNCATION_MARK.encode())


def test_explicit_trace_id_and_release(api):
    caudals.init(api_key="caudals_sk_test_x", base_url=api.url, agent="patient-agent", release="abc123", environment="staging", instrument=False)
    with caudals.trace("t", trace_id="4bf92f35-77b3-4da6-a3ce-929d0e0e4736"):
        pass
    trace = flush_and_get(api, "trace")[0]
    assert trace["id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert trace["release"] == "abc123"
    assert trace["environment"] == "staging"


def test_get_current_helpers_outside_a_trace(sdk):
    assert caudals.get_current_trace() is None
    assert caudals.get_current_span() is None
    assert caudals.get_current_trace_id() is None
    caudals.update_current_trace(name="nothing")
    caudals.update_current_span(name="nothing")


def test_a_turn_becomes_the_events_every_language_sends(api):
    """testdata/turn.json. The other languages run the same turn."""

    def mask(value):
        return json.loads(json.dumps(value).replace("ana@halvia.example", "[email]"))

    question, reply = "Can I take ibuprofen? I am ana@halvia.example", "It depends on your history. A doctor can tell you today."
    caudals.init(api_key=VALID_KEY, base_url=api.url, agent="patient-agent", environment="staging", release="2026.12.1", mask=mask, instrument=False)
    with caudals.trace(name="answer", input=question, session_id="c_81", user_id="p_2209", tags=["web"], metadata={"plan": "basic"}) as trace:
        with caudals.span("retrieval", "search") as span:
            span.set_retrieval("ibuprofen", [{"id": "leaflet-12", "content": "Ibuprofen is not for people with a stomach ulcer.", "score": 0.82, "source": "leaflets"}])
        with caudals.span("llm", "chat", input=[{"role": "user", "content": question}]) as span:
            span.set_model("gpt-5-mini", "openai", {"temperature": 0.2}).set_usage(812, 164).set_output(reply)
        with caudals.span("agent", "booking") as span:
            span.set_agent("booking").set_attribute("attempts", 1)
            with caudals.span("tool", "book") as tool:
                tool.set_tool("book_consultation", call_id="call_1", arguments={"slot": "10:00", "email": "ana@halvia.example"})
                tool.set_error(None, type="SlotTaken", message="That slot is taken")
        trace.set_output(reply)
    caudals.feedback(trace.id, score=1, comment="Thanks, ana@halvia.example", user_id="p_2209")
    assert same_shape(flush_and_get(api)) == json.loads((TESTDATA / "turn.json").read_text(encoding="utf-8"))["events"]


def same_shape(events):
    """Ids become names and times go, so that two runs can be compared."""
    names = {e["id"]: {"trace": "T", "feedback": "F"}.get(e["type"], e.get("name")) for e in events}
    out = []
    for event in events:
        event = {k: v for k, v in event.items() if k not in ("started_at", "ended_at")}
        for key in ("id", "trace_id", "parent_id"):
            if key in event:
                event[key] = names[event[key]]
        out.append(event)
    return out
