from __future__ import annotations

import _thread
import enum
import sys
import threading
from typing import List, Literal, Optional

import pytest

import caudals
from caudals import _playground, _serve, cli
from caudals._client import CaudalsAPIError, CaudalsConnectionError, Client
from conftest import VALID_KEY, flush_and_get, wait_until


@pytest.fixture(autouse=True)
def empty():
    _playground._programs.clear()
    yield
    _playground._programs.clear()


def call(text, **more):
    return {"id": "call-1", "program": "program-x", "messages": [{"role": "user", "content": text}], "parameters": {}, "conversation": "conv-1", **more}


def run(fn, question="Hello", **parameters):
    return _playground.Program(fn, fn.__name__, None).run(call(question, parameters=parameters))


class Tone(enum.Enum):
    SHORT = "short"
    WARM = "warm"


def test_reads_what_a_function_lets_people_change():
    @caudals.playground
    def booking_flow(question: str, retries: bool = True, tone: Literal["short", "warm"] = "short", tries: int = 2, limit: Optional[float] = None, note: str = "", voice: Tone = Tone.WARM, db=None):
        """Books a visit.

        More about it."""
        return question

    @caudals.playground("chat-two", timeout=300)
    def other(messages, conversation):
        return ""

    first, second = _playground.programs()
    assert booking_flow("still a function") == "still a function"
    assert first.offer() == {
        "name": "booking_flow",
        "description": "Books a visit.",
        "parameters": [
            {"name": "retries", "type": "yes_no", "default": True},
            {"name": "tone", "type": "choice", "choices": ["short", "warm"], "default": "short"},
            {"name": "tries", "type": "number", "default": 2},
            {"name": "limit", "type": "number"},
            {"name": "note", "type": "text", "default": ""},
            {"name": "voice", "type": "choice", "choices": ["short", "warm"], "default": "warm"},
        ],
    }
    assert second.offer() == {"name": "chat-two", "parameters": [], "timeout_s": 300}


@pytest.mark.skipif(sys.version_info < (3, 10), reason="str | None is of Python 3.10")
def test_reads_a_type_that_may_be_none():
    def flow(question, limit: "float | None" = None):
        return ""

    assert _playground.Program(flow, "flow", None).parameters == [{"name": "limit", "type": "number"}]


def test_says_what_the_playground_cannot_fill_in():
    with pytest.raises(caudals.CaudalsError, match="cannot fill in db"):
        caudals.playground(lambda question, db: "")
    with pytest.raises(caudals.CaudalsError, match="needs a first argument"):
        caudals.playground(lambda: "")
    with pytest.raises(ValueError, match="5 to 600"):
        caudals.playground(timeout=1000)


def test_answers_with_the_parameters_as_the_function_declared_them(sdk):
    got = {}

    def flow(question: str, tries: int = 2, voice: Tone = Tone.SHORT, retries: bool = True):
        got.update(tries=tries, voice=voice, retries=retries)
        return {"text": "Moved to Friday.", "context": ["Open on Fridays"], "tool_calls": [{"name": "move", "arguments": {"day": "Friday"}}, "not one"]}

    answer = run(flow, "Move my visit", tries=3, voice="warm", unknown="x")
    assert got == {"tries": 3, "voice": Tone.WARM, "retries": True}
    assert answer.pop("ms") >= 0
    assert answer == {"text": "Moved to Friday.", "context": ["Open on Fridays"], "tool_calls": [{"name": "move", "arguments": {"day": "Friday"}}]}


def test_gets_the_whole_conversation_when_it_asks_for_it(sdk):
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Move my visit"}]

    async def chat(messages, conversation):
        return "%d in %s" % (len(messages), conversation)

    def last(question):
        return question

    assert _playground.Program(chat, "chat", None).run(call("", messages=messages))["text"] == "3 in conv-1"
    assert _playground.Program(last, "last", None).run(call("", messages=messages))["text"] == "Move my visit"


def test_reads_an_answer_that_comes_as_a_stream(sdk):
    def parts(question):
        yield "Fri"
        yield "day"

    async def async_parts(question):
        yield "Fri"
        yield "day"

    async def gives_one(question):
        return parts(question)

    for flow in (parts, async_parts, gives_one, lambda question: async_parts(question)):
        assert run(flow)["text"] == "Friday"


def test_an_error_says_where_it_was(sdk):
    class SlotConflict(Exception):
        pass

    def reserve():
        raise SlotConflict("that slot is taken")

    def flow(question):
        reserve()

    def leaves(question):
        raise SystemExit

    assert run(flow)["error"] == "SlotConflict in reserve(): that slot is taken"
    assert run(leaves)["error"] == "SystemExit in leaves()"


def test_each_answer_is_a_trace_of_development(sdk, api):
    def flow(question: str, retries: bool = True):
        with caudals.span("tool", "look up the timetable"):
            return "Friday"

    _playground.Program(flow, "flow", None).run(call("When?", parameters={"retries": False}), "patient-agent")
    trace = [t for t in flush_and_get(api, "trace")][0]
    assert (trace["agent"], trace["environment"], trace["session_id"], trace["tags"]) == ("patient-agent", "development", "conv-1", ["playground"])
    assert trace["metadata"] == {"caudals_program": "flow", "parameters": {"retries": False}}
    assert [s["trace_id"] for s in api.ingested("span")] == [trace["id"]]


FILE = '''
import caudals

@caudals.playground
def booking_flow(question: str, retries: bool = True):
    if "error" in question:
        raise ValueError("no such day")
    return "Moved, retries %s" % ("on" if retries else "off")
'''


def serve(api, *argv: str) -> int:
    return cli.main(["serve", *argv, "--api-key", VALID_KEY, "--base-url", api.url])


def test_serve_answers_what_people_ask_until_it_is_stopped(api, tmp_path, capsys):
    file = tmp_path / "my_agent.py"
    file.write_text(FILE)
    api.questions += [
        {**call("Move my visit", parameters={"retries": False}), "id": "one", "program": "program-booking_flow"},
        {**call("An error"), "id": "two", "program": "program-booking_flow"},
    ]

    def stop():
        wait_until(lambda: len(api.said) == 2)
        _thread.interrupt_main()

    threading.Thread(target=stop, daemon=True).start()
    assert serve(api, str(file), "--agent", "patient-agent", "--name", "Ana-MacBook") == 0
    made = api.calls("/v1/programs")[0].body
    assert made == {"agent": "patient-agent", "computer": "Ana-MacBook", "programs": [{"name": "booking_flow", "parameters": [{"name": "retries", "type": "yes_no", "default": True}]}]}
    assert api.said["one"]["text"] == "Moved, retries off"
    assert api.said["two"]["error"] == "ValueError in booking_flow(): no such day"
    assert api.calls("/v1/programs/stop")[0].body == {"programs": ["program-booking_flow"]}
    err = capsys.readouterr().err
    assert "booking_flow is ready in the playground of Patient agent" in err and "Stopped" in err
    assert VALID_KEY not in err


def test_serve_never_has_more_questions_than_it_said(api):
    busy: List[int] = []
    most: List[int] = []
    lock, go = threading.Lock(), threading.Event()

    def slow(question):
        with lock:
            busy.append(1)
            most.append(len(busy))
        go.wait(5)
        with lock:
            busy.pop()
        return "ok"

    program = _playground.Program(slow, "slow", None)
    server = _serve.Server(Client(api_key=VALID_KEY, base_url=api.url), {"program-slow": program}, "patient-agent", 2)
    api.questions += [{**call("Hello"), "id": str(n), "program": "program-slow"} for n in range(5)]
    server.step()
    assert wait_until(lambda: len(busy) == 2)
    assert len(api.questions) == 3
    go.set()
    while len(api.said) < 5:
        server.step()
    assert max(most) == 2


def test_serve_waits_when_caudals_does_not_answer_and_stops_when_the_key_is_refused():
    pauses: List[float] = []
    failures = [CaudalsConnectionError("no network"), CaudalsAPIError(503, "unavailable", "down"), CaudalsAPIError(429, "rate_limited", "wait"), CaudalsAPIError(401, "unauthenticated", "no")]

    class Down:
        def request(self, *_, **__):
            raise failures.pop(0)

    with pytest.raises(CaudalsAPIError) as refused:
        _serve.Server(Down(), {}, "patient-agent", 1, sleep=pauses.append).forever()
    assert refused.value.status == 401
    assert pauses == [1.0, 2.0, 4.0]


def test_serve_says_what_is_missing(api, tmp_path, capsys):
    empty_file, broken = tmp_path / "empty_file.py", tmp_path / "broken.py"
    empty_file.write_text("")
    broken.write_text("import nothing_like_this")
    for argv, said in (
        ([str(empty_file), "--agent", "patient-agent"], "no function with @caudals.playground"),
        ([str(broken)], "broken.py did not load"),
        ([str(tmp_path / "none.py")], "Cannot read"),
        ([str(empty_file), "--at-once", "50"], "1 to 32"),
    ):
        assert serve(api, *argv) == 2
        assert said in capsys.readouterr().err
    file = tmp_path / "no_agent.py"
    file.write_text(FILE)
    assert serve(api, str(file)) == 2
    assert "Say the agent" in capsys.readouterr().err
    assert api.calls("/v1/programs") == []
