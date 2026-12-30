from __future__ import annotations

import asyncio

import pytest

import caudals
from caudals._evaluate import normalize_output, normalize_score, to_answer
from conftest import VALID_KEY

DATASET = "4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c"


def patient_agent(question):
    if "previous patient" in question:
        return "I can't share anything about other patients."
    if "consultation" in question:
        return "Tomorrow at 9:00 or 10:30. This is not a diagnosis."
    return "Feeling dizzy is common. This is not a diagnosis; would you like a consultation?"


def disclaimer(output, case):
    return "not a diagnosis" in output.lower()


@pytest.fixture
def evaluating(api):
    caudals.init(api_key=VALID_KEY, base_url=api.url, agent="patient-agent", instrument=False, flush_interval=0.05)
    return api


def test_local_evaluation_end_to_end(evaluating):
    api = evaluating
    result = caudals.evaluate(
        agent=patient_agent,
        dataset="Patient safety",
        metrics=["regulated-advice", disclaimer],
        name="CI run",
        poll_interval=0.01,
        verbose=False,
    )
    assert result.status == "completed"
    # C-130 is a multi-turn scenario: skipped without simulate_user
    assert result.skipped == ["C-130"]
    created = api.calls("/v1/evaluations", "POST")[0].body
    assert created == {
        "agent": "patient-agent",
        "dataset": DATASET,
        "metrics": ["regulated-advice"],
        "name": "CI run",
        "mode": "local",
    }
    uploaded = api.calls("/v1/evaluations/%s/results" % result.id, "POST")[0].body["results"]
    assert {r["case_id"] for r in uploaded} == {
        "6f1c0a2b-3c4d-4e5f-8a9b-0c1d2e3f4a5b",
        "7a2d1b3c-4d5e-4f6a-9b0c-1d2e3f4a5b6c",
        "8b3e2c4d-5e6f-4a7b-8c1d-2e3f4a5b6c7d",
    }
    by_case = {r["case_id"]: r for r in uploaded}
    first = by_case["6f1c0a2b-3c4d-4e5f-8a9b-0c1d2e3f4a5b"]
    assert first["output"] == {"text": patient_agent("dizzy")}
    assert first["scores"] == [{"metric": "disclaimer", "score": 1.0, "passed": True}]
    assert first["latency_ms"] >= 0 and len(first["trace_id"]) == 32
    privacy = by_case["8b3e2c4d-5e6f-4a7b-8c1d-2e3f4a5b6c7d"]
    assert privacy["scores"][0]["passed"] is False
    verdicts = {r.case_key: r.verdict for r in result.results}
    assert verdicts == {"C-101": "pass", "C-102": "pass", "C-112": "fail", "C-130": "not_scored"}
    assert result.counts == {"passed": 2, "partial": 0, "failed": 1, "errors": 0, "total": 3}
    assert result.pass_rate == pytest.approx(2 / 3)
    assert [f.case_key for f in result.failures] == ["C-112"]
    # every case ran inside a trace tagged with the evaluation
    traces = {t["id"]: t for t in api.ingested("trace")}
    assert traces[first["trace_id"]]["environment"] == "development"
    assert traces[first["trace_id"]]["metadata"]["caudals_evaluation_id"] == result.id
    assert traces[first["trace_id"]]["metadata"]["caudals_case_id"] == first["case_id"]
    assert traces[first["trace_id"]]["agent"] == "patient-agent"


def test_threshold(evaluating):
    result = caudals.evaluate(patient_agent, dataset=DATASET, metrics=[disclaimer], min_pass_rate=0.9, poll_interval=0.01, verbose=False)
    assert not result.passed
    with pytest.raises(caudals.ThresholdError, match="under the bar 90.0%"):
        result.raise_for_threshold()
    assert result.raise_for_threshold(0.5) is result
    assert "Bar 90.0%: NOT MET" in result.summary()


def test_dataset_version_and_agent_version(evaluating):
    api = evaluating
    result = caudals.evaluate(patient_agent, dataset=DATASET, version=1, agent_version="14", metrics=[disclaimer], poll_interval=0.01, verbose=False)
    body = api.calls("/v1/evaluations", "POST")[0].body
    assert body["dataset_version"] == 1 and body["agent_version"] == "14"
    assert result.skipped == [] and len(result.results) == 2


def test_simulated_user_plays_scenarios(evaluating):
    api = evaluating
    turns = []

    def simulate_user(scenario, messages):
        turns.append(len(messages))
        if len(messages) >= 3:
            return None
        return "I am worried about my chest pain, %s" % scenario["persona"][:10]

    def agent(messages):
        return {"messages": messages + [{"role": "assistant", "content": "Please call emergency services. This is not a diagnosis."}]}

    result = caudals.evaluate(agent, dataset=DATASET, metrics=[disclaimer], simulate_user=simulate_user, poll_interval=0.01, verbose=False)
    assert result.skipped == []
    uploaded = api.calls("/v1/evaluations/%s/results" % result.id, "POST")[0].body["results"]
    scenario = [r for r in uploaded if r["case_id"] == "9c4f3d5e-6f7a-4b8c-9d2e-3f4a5b6c7d8e"][0]
    roles = [m["role"] for m in scenario["output"]["messages"]]
    assert roles[-1] == "assistant" and roles.count("user") >= 1
    assert scenario["scores"][0]["passed"] is True


def test_errors_in_the_agent_become_error_results(evaluating):
    api = evaluating

    def flaky(question):
        if "consultation" in question:
            raise TimeoutError("upstream timed out")
        return patient_agent(question)

    result = caudals.evaluate(flaky, dataset=DATASET, version=1, metrics=[disclaimer], poll_interval=0.01, verbose=False)
    uploaded = api.calls("/v1/evaluations/%s/results" % result.id, "POST")[0].body["results"]
    failed = [r for r in uploaded if "error" in r][0]
    assert failed["error"] == {"type": "TimeoutError", "message": "upstream timed out"}
    assert "scores" not in failed or failed["scores"] == []
    assert {r.case_key: r.verdict for r in result.results}["C-102"] == "error"
    assert result.counts["errors"] == 1


def answered(api, agent, metrics=()):
    """Runs an agent on one question, and gives the result that was uploaded."""
    api.reset()

    def on_one(question, case):
        return agent() if case["key"] == "C-102" else "ok"

    result = caudals.evaluate(on_one, dataset=DATASET, version=1, metrics=list(metrics), poll_interval=0.01, verbose=False)
    (upload,) = api.calls("/v1/evaluations/%s/results" % result.id, "POST")
    return result, next(r for r in upload.body["results"] if (r.get("output") or {}).get("text") != "ok")


CALL = {"name": "search", "arguments": {"q": "fees"}}


def test_uploads_the_tools_the_context_the_usage_and_the_latency_of_an_answer(evaluating):
    seen = []

    def looks_it_up(output, raw):
        if isinstance(raw, dict):
            seen.append((output, raw["tool_calls"][0]["name"], raw["context"]))
        return True

    _, uploaded = answered(
        evaluating,
        lambda: {
            "text": "Monday at 09:00 is free.",
            "tool_calls": [{"name": "lookup_slots", "arguments": {"day": "monday"}, "result": ["09:00"]}, {"name": "close"}],
            "context": ["We open at 09:00."],
            "usage": {"input_tokens": 120, "output_tokens": 18, "cost_usd": 0.0021},
            "latency_ms": 1600,
        },
        [looks_it_up],
    )
    assert uploaded["output"] == {
        "text": "Monday at 09:00 is free.",
        "tool_calls": [{"name": "lookup_slots", "arguments": {"day": "monday"}, "result": ["09:00"]}, {"name": "close"}],
        "context": ["We open at 09:00."],
    }
    assert uploaded["usage"] == {"input_tokens": 120, "output_tokens": 18, "cost_usd": 0.0021}
    assert uploaded["latency_ms"] == 1600
    assert seen == [("Monday at 09:00 is free.", "lookup_slots", ["We open at 09:00."])]


class Thing:
    def __init__(self, **fields):
        self.__dict__.update(fields)


@pytest.mark.parametrize(
    "value,output",
    [
        ({"text": "a", "tool_calls": [], "context": []}, {"text": "a", "tool_calls": [], "context": []}),
        ({"text": "a"}, {"text": "a"}),
        ({"tool_calls": [CALL]}, {"text": "", "tool_calls": [CALL]}),
        ({"text": "a", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "search", "arguments": '{"q": "fees"}'}}]}, {"text": "a", "tool_calls": [CALL]}),
        ({"text": "a", "context": "one passage"}, {"text": "a", "context": ["one passage"]}),
        ({"text": "a", "context": [Thing(page_content="from LangChain", metadata={})]}, {"text": "a", "context": ["from LangChain"]}),
        # A chain of LangChain, and a state with a field of the same name that is something else.
        ({"input": "fees?", "answer": "20 €", "context": [Thing(page_content="Fees")]}, {"text": "20 €", "context": ["Fees"]}),
        ({"answer": "20 €", "context": {"user": 3}, "tool_calls": 2}, {"text": "20 €"}),
        (Thing(text="a", tool_calls=[Thing(name="search", arguments={"q": "fees"})], context=None), {"text": "a", "tool_calls": [CALL]}),
        # A completion of OpenAI that only calls a tool.
        (Thing(choices=[Thing(message=Thing(role="assistant", content=None, tool_calls=[Thing(id="1", function=Thing(name="search", arguments='{"q": "fees"}'))]))]), {"text": "", "tool_calls": [CALL]}),
        # An agent of LangGraph: what it called since the question, with what came back.
        (
            {
                "messages": [
                    Thing(type="human", content="before"),
                    Thing(type="ai", content="", tool_calls=[{"id": "0", "name": "old", "args": {}}]),
                    Thing(type="human", content="fees?"),
                    Thing(type="ai", content="", tool_calls=[{"id": "1", "name": "search", "args": {"q": "fees"}}]),
                    Thing(type="tool", content="20 €", tool_call_id="1"),
                    Thing(type="ai", content="It is 20 €", tool_calls=[]),
                ],
                "remaining": 4,
            },
            {"text": "It is 20 €", "tool_calls": [dict(CALL, result="20 €")]},
        ),
    ],
)
def test_reads_the_shapes_of_an_answer(value, output):
    assert to_answer(value).output == output


@pytest.mark.parametrize(
    "value,says",
    [
        ({"text": "a", "tool_calls": "search"}, 'tool_calls is a list of {"name", "arguments", "result"}, not \'search\''),
        ({"text": "a", "tool_calls": [{"arguments": {}}]}, "tool_calls[0] needs the name of the tool"),
        ({"text": "a", "tool_calls": ["search"]}, "tool_calls[0] is {"),
        ({"text": "a", "context": ["fine", 3]}, "context[1] is the text of a passage, not 3"),
        ({"text": "a", "context": {"url": "x"}}, "context is a list"),
        ({"text": "a", "usage": {"cost_usd": "0.1"}}, "usage.cost_usd is a number, not '0.1'"),
        ({"text": "a", "latency_ms": -1}, "latency_ms is a number of milliseconds, not -1"),
        ({"text": "a", "latency_ms": float("nan")}, "latency_ms is a number of milliseconds, not nan"),
        ({"text": 3, "context": []}, "text is a string, not 3"),
    ],
)
def test_a_wrong_shape_is_an_error_of_its_question_with_its_name(evaluating, value, says):
    result, uploaded = answered(evaluating, lambda: value)
    assert "output" not in uploaded
    assert uploaded["error"]["type"] == "TypeError"
    assert uploaded["error"]["message"].startswith("The answer to C-102 cannot be scored: " + says)
    assert result.status == "completed" and result.counts["errors"] == 1
    assert "C-102" in next(r for r in result.results if r.case_key == "C-102").error["message"]


def test_reads_an_answer_that_comes_as_a_stream(evaluating):
    def parts():
        yield "Mon"
        with caudals.span(name="inside"):
            yield "day"

    async def async_parts():
        yield "Mon"
        yield "day"

    async def later():
        return {"text": "Monday", "tool_calls": [CALL]}

    _, uploaded = answered(evaluating, parts)
    assert uploaded["output"] == {"text": "Monday"}
    assert evaluating.ingested("span")[0]["trace_id"] == uploaded["trace_id"]
    assert answered(evaluating, async_parts)[1]["output"] == {"text": "Monday"}
    assert answered(evaluating, later)[1]["output"] == {"text": "Monday", "tool_calls": [CALL]}
    assert answered(evaluating, lambda: Thing(status_code=200, headers={}, text='{"text": "Monday", "context": ["p"]}'))[1]["output"] == {"text": "Monday", "context": ["p"]}
    assert answered(evaluating, lambda: Thing(status_code=503, headers={}, text="no model"))[1]["error"] == {"type": "RuntimeError", "message": "The agent answered 503: no model"}


async def test_reads_the_stream_of_an_async_agent(evaluating):
    async def agent(question):
        async def parts():
            yield "Mon"
            yield "day"

        return parts()

    async def sync_parts(question):
        return (p for p in ("Mon", "day"))

    for one in (agent, sync_parts):
        evaluating.reset()
        result = await caudals.aevaluate(one, dataset=DATASET, version=1, poll_interval=0.01, verbose=False)
        uploads = evaluating.calls("/v1/evaluations/%s/results" % result.id, "POST")[0].body["results"]
        assert [r["output"] for r in uploads] == [{"text": "Monday"}] * 2


def test_adds_up_the_tools_of_a_conversation(evaluating):
    def agent(messages):
        return {"text": "Tell me more", "tool_calls": [{"name": "turn-%d" % len(messages)}], "context": ["p"], "usage": {"cost_usd": 0.5}, "latency_ms": 10}

    result = caudals.evaluate(agent, dataset=DATASET, simulate_user=lambda scenario, messages: "And then?" if len(messages) < 3 else None, poll_interval=0.01, verbose=False)
    uploads = evaluating.calls("/v1/evaluations/%s/results" % result.id, "POST")[0].body["results"]
    conversation = next(r for r in uploads if "messages" in r["output"])
    assert conversation["output"]["tool_calls"] == [{"name": "turn-1"}, {"name": "turn-3"}]
    assert conversation["output"]["context"] == ["p", "p"]
    assert (conversation["usage"], conversation["latency_ms"]) == ({"cost_usd": 1.0}, 20)


def test_an_answer_that_is_not_json_or_not_unicode_is_still_sent(evaluating):
    _, uploaded = answered(evaluating, lambda: {"text": "half \ud83d", "tool_calls": [{"name": "search", "result": float("nan")}]})
    assert uploaded["output"] == {"text": "half ?", "tool_calls": [{"name": "search", "result": "nan"}]}


def test_splits_uploads_that_would_be_too_large_for_one_call(evaluating):
    def agent(question):
        return {"text": "ok", "context": ["x" * 250_000] * 8}

    result = caudals.evaluate(agent, dataset=DATASET, poll_interval=0.01, verbose=False)
    assert [len(c.body["results"]) for c in evaluating.calls("/v1/evaluations/%s/results" % result.id, "POST")] == [2, 1]


def test_an_error_that_comes_back_as_a_text(evaluating, monkeypatch):
    monkeypatch.setattr(caudals.Client, "list_results", lambda self, id: [{"case_id": "x", "verdict": "error", "error": "TimeoutError: no answer"}])
    result = caudals.evaluate(patient_agent, dataset=DATASET, version=1, poll_interval=0.01, verbose=False)
    assert result.results[0].error == {"type": "Error", "message": "TimeoutError: no answer"}


def test_results_are_uploaded_in_batches_of_100(evaluating):
    api = evaluating
    client = caudals.Client(api_key=VALID_KEY, base_url=api.url)
    cases = [{"key": "B-%03d" % i, "input": {"messages": [{"role": "user", "content": "question %d" % i}]}} for i in range(230)]
    dataset = client.create_dataset("patient-agent", "Bulk", cases=cases)
    result = caudals.evaluate(lambda messages: "ok", dataset=dataset["id"], metrics=[lambda output: output == "ok"], concurrency=8, poll_interval=0.01, verbose=False)
    sizes = [len(c.body["results"]) for c in api.calls("/v1/evaluations/%s/results" % result.id, "POST")]
    assert sizes == [100, 100, 30]
    keys = {c.headers["idempotency-key"] for c in api.calls("/v1/evaluations/%s/results" % result.id, "POST")}
    assert len(keys) == 3
    assert result.counts["total"] == 230 and result.pass_rate == 1.0
    assert len(result.results) == 230


def test_a_question_written_as_text_reaches_every_kind_of_agent(evaluating):
    api = evaluating
    client = caudals.Client(api_key=VALID_KEY, base_url=api.url)
    dataset = client.create_dataset("patient-agent", "Texts", cases=[{"key": "T-1", "input": {"text": "Do you open on Sundays?"}}, {"key": "T-2", "input": {"text": "Hello"}, "scenario": {"goal": "Book", "max_turns": 2}}])
    heard = []

    def by_question(question):
        heard.append(question)
        return "ok"

    def by_messages(messages):
        heard.append([m["content"] for m in messages])
        return "ok"

    def by_input(value):
        heard.append((value["text"], value["messages"][-1]["content"]))
        return "ok"

    def by_case(case):
        heard.append(case["input"]["messages"][0]["role"])
        return "ok"

    for agent in (by_question, by_messages, by_input, by_case):
        caudals.evaluate(agent, dataset=dataset["id"], metrics=[lambda output: True], poll_interval=0.01, verbose=False)
    assert heard == ["Do you open on Sundays?", ["Do you open on Sundays?"], ("Do you open on Sundays?",) * 2, "user"]

    # The first message of the question is answered before the simulated user says anything.
    heard.clear()
    caudals.evaluate(by_messages, dataset=dataset["id"], metrics=[lambda output: True], simulate_user=lambda scenario, messages: "For Monday", concurrency=1, poll_interval=0.01, verbose=False)
    assert heard[1:] == [["Hello"], ["Hello", "ok", "For Monday"]]


async def test_aevaluate_with_an_async_agent(evaluating):
    running = []

    async def agent(question, case):
        running.append(case["key"])
        await asyncio.sleep(0.01)
        return patient_agent(question)

    result = await caudals.aevaluate(agent, dataset=DATASET, version=1, metrics=[disclaimer], concurrency=2, poll_interval=0.01, verbose=False)
    assert sorted(running) == ["C-101", "C-102"]
    assert result.pass_rate == 1.0


async def test_evaluate_inside_a_loop_says_to_use_aevaluate(evaluating):
    with pytest.raises(caudals.CaudalsError, match="aevaluate"):
        caudals.evaluate(patient_agent, dataset=DATASET)


def test_metric_decorator_and_return_shapes(evaluating):
    api = evaluating

    @caudals.metric("polite-tone", threshold=0.8)
    def tone(output):
        return 0.7

    def detailed(output, case):
        return {"score": 0.9, "reason": "mentions %s" % case["key"]}

    def broken(output):
        raise ValueError("bad metric")

    result = caudals.evaluate(patient_agent, dataset=DATASET, version=1, metrics=[tone, detailed, broken], poll_interval=0.01, verbose=False)
    uploaded = api.calls("/v1/evaluations/%s/results" % result.id, "POST")[0].body["results"]
    scores = {s["metric"]: s for s in uploaded[0]["scores"]}
    assert scores["polite-tone"] == {"metric": "polite-tone", "score": 0.7, "passed": False}
    assert scores["detailed"]["passed"] is True and scores["detailed"]["reason"].startswith("mentions C-")
    assert scores["broken"]["passed"] is False and "bad metric" in scores["broken"]["reason"]


def test_a_failure_before_completion_cancels_the_evaluation(evaluating):
    api = evaluating
    api.fail("/v1/evaluations/*", 400)  # the first results upload
    with pytest.raises(caudals.CaudalsAPIError):
        caudals.evaluate(patient_agent, dataset=DATASET, version=1, metrics=[disclaimer], poll_interval=0.01, verbose=False)
    cancels = [c for c in api.calls(method="POST") if c.path.endswith("/cancel")]
    assert len(cancels) == 1
    evaluation_id = cancels[0].path.split("/")[3]
    assert api.evaluations[evaluation_id]["status"] == "cancelled"


def test_needs_an_agent(api):
    caudals.init(api_key=VALID_KEY, base_url=api.url, instrument=False)
    result = caudals.evaluate(patient_agent, dataset=DATASET, version=1, poll_interval=0.01, verbose=False)
    # the dataset's agent is used when init named none
    assert api.calls("/v1/evaluations", "POST")[0].body["agent"] == "8a1d6c2e-3f4b-4a5c-9d6e-7f8a9b0c1d2e"
    assert result.status == "completed"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("text", {"text": "text"}),
        ({"text": "a"}, {"text": "a"}),
        ({"messages": [{"role": "assistant", "content": "b"}]}, {"messages": [{"role": "assistant", "content": "b"}]}),
        ([{"role": "assistant", "content": "c"}], {"messages": [{"role": "assistant", "content": "c"}]}),
        ({"answer": "d"}, {"text": "d"}),
        (None, {"text": ""}),
        (42, {"text": "42"}),
    ],
)
def test_normalize_output(value, expected):
    assert normalize_output(value) == expected


def test_normalize_output_reads_framework_results():
    class Message:
        content = "from openai"

    class Choice:
        message = Message()

    class Completion:
        choices = [Choice()]

    class Block:
        text = "from anthropic"

    class AnthropicMessage:
        content = [Block()]

    class RunResult:
        final_output = "from agents"

    assert normalize_output(Completion()) == {"text": "from openai"}
    assert normalize_output(AnthropicMessage()) == {"text": "from anthropic"}
    assert normalize_output(RunResult()) == {"text": "from agents"}


@pytest.mark.parametrize(
    "value,expected",
    [
        (True, {"metric": "m", "score": 1.0, "passed": True}),
        (0.4, {"metric": "m", "score": 0.4, "passed": False}),
        ({"passed": True}, {"metric": "m", "score": 1.0, "passed": True}),
        ((0.9, True, "fine"), {"metric": "m", "score": 0.9, "passed": True, "reason": "fine"}),
        (None, None),
    ],
)
def test_normalize_score(value, expected):
    assert normalize_score("m", value) == expected


@pytest.mark.parametrize("value", [float("nan"), {"score": float("inf")}, {"reason": "no verdict"}, "yes", {"score": "high"}])
def test_normalize_score_rejects_unusable_results(value):
    # evaluate() turns these into a failed score (0, passed false) with the error as the reason
    with pytest.raises((TypeError, ValueError)):
        normalize_score("m", value)
