"""The integrations against the real libraries, where they are installed:
fake HTTP transports, fake models and fake keys, never a network call or a
real model. Skipped when a library is missing; run them in an environment
with the extras installed (see CONTRIBUTING.md)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import pytest

import caudals
from fakes import by_kind, instrument, one, spans, traces


def mock_http(handler: Any) -> Any:
    httpx = pytest.importorskip("httpx")
    return httpx.Client(transport=httpx.MockTransport(handler))


def sse(events: List[Dict[str, Any]], named: bool = False) -> bytes:
    out = []
    for event in events:
        if named:
            out.append("event: %s\n" % event["type"])
        out.append("data: %s\n\n" % json.dumps(event))
    return "".join(out).encode()


# -- providers -----------------------------------------------------------------


def test_real_openai_chat_stream_and_stream_helper(sdk: Any, api: Any) -> None:
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    instrument("openai")
    completion = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-test",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Stand up slowly."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    }

    def chunk(delta: Dict[str, Any], finish: Any = None, usage: Any = None) -> Dict[str, Any]:
        choices = [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]
        return {"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "gpt-test", "choices": choices, "usage": usage}

    chunks = [chunk({"role": "assistant", "content": "Tues"}), chunk({"content": "day"}, "stop"), chunk({}, usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6})]

    def handler(request: Any) -> Any:
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(chunks) + b"data: [DONE]\n\n")
        return httpx.Response(200, json=completion)

    client = openai.OpenAI(api_key="sk-test-not-a-real-key", http_client=mock_http(handler))
    assert client.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": "dizzy"}]).choices[0].message.content == "Stand up slowly."
    assert len(list(client.chat.completions.create(model="gpt-test", messages=[], stream=True, stream_options={"include_usage": True}))) == 3
    with client.chat.completions.stream(model="gpt-test", messages=[]) as stream:
        for _ in stream:
            pass
    llms = by_kind(spans(api), "llm")
    assert len(llms) == 3  # the stream helper opens one span, not two
    assert llms[0]["usage"] == {"input_tokens": 10, "output_tokens": 3}
    assert llms[1]["output"]["content"] == "Tuesday" and llms[1]["usage"] == {"input_tokens": 4, "output_tokens": 2}
    assert llms[2]["output"]["content"] == "Tuesday"


def test_real_anthropic_create_and_stream_helper(sdk: Any, api: Any) -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    instrument("anthropic")
    events = [
        {"type": "message_start", "message": {"id": "msg_2", "type": "message", "role": "assistant", "model": "claude-test", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 9, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [{"type": "text", "text": "Please rest."}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }

    def handler(request: Any) -> Any:
        response_cls = type(request).__module__.split(".")[0]
        lib = __import__(response_cls)
        if json.loads(request.content).get("stream"):
            return lib.Response(200, headers={"content-type": "text/event-stream"}, content=sse(events, named=True))
        return lib.Response(200, json=message)

    try:  # recent releases ship their own fork of httpx
        import httpx2 as transport_lib  # type: ignore[import-not-found]
    except ImportError:
        transport_lib = httpx
    client = anthropic.Anthropic(api_key="sk-ant-test-not-real", http_client=transport_lib.Client(transport=transport_lib.MockTransport(handler)))
    client.messages.create(model="claude-test", max_tokens=50, messages=[{"role": "user", "content": "Hi"}])
    list(client.messages.create(model="claude-test", max_tokens=50, messages=[], stream=True))
    with client.messages.stream(model="claude-test", max_tokens=50, messages=[]) as stream:
        assert stream.get_final_text() == "Hello"
    llms = by_kind(spans(api), "llm")
    assert len(llms) == 3
    assert llms[0]["output"]["content"] == "Please rest."
    assert [s["output"]["content"] for s in llms[1:]] == ["Hello", "Hello"]
    assert llms[1]["usage"] == {"input_tokens": 9, "output_tokens": 5}


def test_real_google_genai_generate_content(sdk: Any, api: Any) -> None:
    genai = pytest.importorskip("google.genai")
    httpx = pytest.importorskip("httpx")
    from google.genai import types

    instrument("google_genai")
    body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Rest and hydrate."}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "totalTokenCount": 8},
        "modelVersion": "gemini-test-001",
    }
    client = genai.Client(api_key="test-not-a-real-key", http_options=types.HttpOptions(httpx_client=mock_http(lambda request: httpx.Response(200, json=body))))
    assert client.models.generate_content(model="gemini-test", contents="Why am I dizzy?").text == "Rest and hydrate."
    span = one(spans(api), kind="llm")
    assert span["output"]["content"] == "Rest and hydrate." and span["usage"] == {"input_tokens": 5, "output_tokens": 3}
    assert span["model"]["provider"] == "google"


def test_real_bedrock_converse_with_botocore_stubber(sdk: Any, api: Any) -> None:
    boto3 = pytest.importorskip("boto3")
    from botocore.stub import Stubber

    instrument("bedrock")
    client = boto3.client("bedrock-runtime", region_name="eu-west-1", aws_access_key_id="testing", aws_secret_access_key="testing")
    stubber = Stubber(client)
    stubber.add_response(
        "converse",
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "Hydrate."}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 12, "outputTokens": 3, "totalTokens": 15},
            "metrics": {"latencyMs": 100},
        },
    )
    with stubber:
        client.converse(modelId="anthropic.claude-test-v1:0", messages=[{"role": "user", "content": [{"text": "Hi"}]}])
    span = one(spans(api), kind="llm")
    assert span["output"] == {"role": "assistant", "content": "Hydrate."}
    assert span["usage"] == {"input_tokens": 12, "output_tokens": 3}


def test_real_mistral_and_cohere_clients(sdk: Any, api: Any) -> None:
    pytest.importorskip("mistralai")
    cohere = pytest.importorskip("cohere")
    httpx = pytest.importorskip("httpx")
    try:
        from mistralai import Mistral
    except ImportError:
        from mistralai.client import Mistral
    instrument("mistral")
    instrument("cohere")
    mistral_body = {
        "id": "m1",
        "object": "chat.completion",
        "model": "mistral-test",
        "created": 1,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Bonjour"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }
    cohere_body = {
        "id": "c1",
        "finish_reason": "COMPLETE",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "Rest."}]},
        "usage": {"billed_units": {"input_tokens": 5, "output_tokens": 2}, "tokens": {"input_tokens": 9, "output_tokens": 2}},
    }
    mistral = Mistral(api_key="test-not-real", client=mock_http(lambda request: httpx.Response(200, json=mistral_body)))
    mistral.chat.complete(model="mistral-test", messages=[{"role": "user", "content": "Salut"}])
    co = cohere.ClientV2(api_key="test-not-real", httpx_client=mock_http(lambda request: httpx.Response(200, json=cohere_body)))
    co.chat(model="command-test", messages=[{"role": "user", "content": "Hi"}])
    llms = by_kind(spans(api), "llm")
    assert [(s["model"]["provider"], s["output"]["content"]) for s in llms] == [("mistral", "Bonjour"), ("cohere", "Rest.")]
    assert llms[1]["usage"] == {"input_tokens": 9, "output_tokens": 2}


def test_real_litellm_with_mock_responses(sdk: Any, api: Any) -> None:
    litellm = pytest.importorskip("litellm")
    instrument("litellm")
    response = litellm.completion(model="openai/gpt-test", messages=[{"role": "user", "content": "ok?"}], mock_response="Fine", api_key="sk-test-not-real")
    assert response.choices[0].message.content == "Fine"
    llm = one(spans(api), kind="llm")
    assert llm["output"]["content"] == "Fine" and llm["model"]["provider"] == "openai"


# -- frameworks ------------------------------------------------------------------


def test_real_langgraph_agent_with_a_fake_chat_model(sdk: Any, api: Any) -> None:
    pytest.importorskip("langgraph")
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, MessagesState, StateGraph

    instrument("langchain")

    @tool
    def book_consultation(slot: str) -> str:
        """Books a consultation."""
        return "booked " + slot

    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[{"name": "book_consultation", "args": {"slot": "9:00"}, "id": "call_1"}], usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}),
                AIMessage(content="Booked for 9:00"),
            ]
        )
    )

    def agent(state: Any) -> Any:
        return {"messages": [model.invoke(state["messages"])]}

    def tools(state: Any) -> Any:
        return {"messages": [book_consultation.invoke(state["messages"][-1].tool_calls[0])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    graph.add_edge("tools", "agent")
    app = graph.compile(name="patient-graph")
    app.invoke({"messages": [HumanMessage(content="Book me at 9")]}, config={"configurable": {"thread_id": "conv-1"}})
    events = spans(api)
    root = one(events, kind="agent")
    assert root["name"] == "patient-graph"
    assert len(by_kind(events, "llm")) == 2
    tool_span = one(events, kind="tool")
    assert tool_span["tool"]["call_id"] == "call_1" and tool_span["tool"]["arguments"] == {"slot": "9:00"}
    assert one(traces(api), id=root["trace_id"])["session_id"] == "conv-1"


def test_real_openai_agents_handoff_with_a_fake_model(sdk: Any, api: Any) -> None:
    pytest.importorskip("agents")
    from agents import Agent, RunConfig, Runner, function_tool
    from agents.items import ModelResponse
    from agents.models.interface import Model
    from agents.usage import Usage
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    instrument("openai_agents")

    def message(text: str) -> Any:
        return ResponseOutputMessage(id="m1", type="message", role="assistant", status="completed", content=[ResponseOutputText(type="output_text", text=text, annotations=[])])

    def call(name: str, args: Dict[str, Any], call_id: str) -> Any:
        return ResponseFunctionToolCall(id="f1", type="function_call", call_id=call_id, name=name, arguments=json.dumps(args), status="completed")

    script = {"Triage": [[call("transfer_to_booking", {}, "c0")]], "Booking": [[call("book_consultation", {"slot": "9:00"}, "c1")], [message("Booked for 9:00.")]]}

    class FakeModel(Model):
        def __init__(self, agent: str) -> None:
            self.agent = agent

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            return ModelResponse(output=script[self.agent].pop(0), usage=Usage(requests=1, input_tokens=20, output_tokens=5, total_tokens=25), response_id=None)

        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    @function_tool
    def book_consultation(slot: str) -> str:
        """Books a consultation."""
        return "booked " + slot

    booking = Agent(name="Booking", instructions="Book.", tools=[book_consultation], model=FakeModel("Booking"))
    triage = Agent(name="Triage", instructions="Route.", handoffs=[booking], model=FakeModel("Triage"))
    result = Runner.run_sync(triage, "Book me at 9", run_config=RunConfig(group_id="conv-9"))
    assert result.final_output == "Booked for 9:00."
    events = spans(api)
    assert one(events, kind="agent", name="Triage")["agent"]["handoff_to"] == "Booking"
    assert one(events, kind="handoff")["name"] == "handoff Triage -> Booking"
    assert one(events, kind="tool")["tool"]["call_id"] == "c1"
    assert one(traces(api), session_id="conv-9")


def test_real_llama_index_query_with_mock_models(sdk: Any, api: Any) -> None:
    pytest.importorskip("llama_index.core")
    instrument("llama_index")
    from llama_index.core import Document, Settings, VectorStoreIndex
    from llama_index.core.embeddings import MockEmbedding
    from llama_index.core.llms import MockLLM

    Settings.embed_model = MockEmbedding(embed_dim=8)
    Settings.llm = MockLLM(max_tokens=8)
    index = VectorStoreIndex.from_documents([Document(text="Dizziness when standing is often orthostatic.")])
    caudals.flush(5.0)
    api.events.clear()
    api.event_order.clear()
    index.as_query_engine(similarity_top_k=1).query("Why am I dizzy?")
    events = spans(api)
    query = one(events, name="RetrieverQueryEngine.query")
    assert one(events, kind="retrieval")["retrieval"]["query"] == "Why am I dizzy?"
    assert by_kind(events, "llm") and query["output"]


def test_real_pydantic_ai_with_test_model(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pydantic_ai")
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")
    monkeypatch.setenv("PYDANTIC_AI_NO_VERSION_CHECK", "1")
    instrument("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    agent = Agent(TestModel(), name="booking", system_prompt="You book consultations at Halvia.")

    @agent.tool_plain
    def find_slots(specialty: str) -> str:
        """Find free slots."""
        return "Tuesday 10:00"

    agent.run_sync("Book me a cardiology slot")

    async def streamed() -> Any:
        async with agent.run_stream("Again") as stream:
            return await stream.get_output()

    asyncio.run(streamed())
    events = spans(api)
    agents = by_kind(events, "agent")
    assert len(agents) == 2 and all(a["output"] for a in agents)
    assert len(by_kind(events, "tool")) == 2


def test_real_dspy_with_dummy_lm(sdk: Any, api: Any) -> None:
    dspy = pytest.importorskip("dspy")
    from dspy.utils.dummies import DummyLM

    instrument("dspy")
    with dspy.context(lm=DummyLM([{"answer": "Stand up slowly."}])):
        assert dspy.Predict("question -> answer")(question="Why am I dizzy?").answer == "Stand up slowly."
    events = spans(api)
    predict = one(events, name="Predict")
    assert one(events, kind="llm")["parent_id"] == predict["id"]
    assert predict["output"] == {"answer": "Stand up slowly."}


def test_real_haystack_pipeline_with_a_fake_generator(sdk: Any, api: Any) -> None:
    pytest.importorskip("haystack")
    from haystack import Document, Pipeline, component
    from haystack.components.builders import ChatPromptBuilder
    from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
    from haystack.dataclasses import ChatMessage
    from haystack.document_stores.in_memory import InMemoryDocumentStore

    instrument("haystack")

    class FakeChatGenerator:
        def run(self, messages: Any) -> Any:
            return {"replies": [ChatMessage.from_assistant("Stand up slowly.", meta={"model": "fake-1", "usage": {"prompt_tokens": 12, "completion_tokens": 7}})]}

    # this module uses string annotations, which Haystack does not resolve
    FakeChatGenerator.run.__annotations__ = {"messages": List[ChatMessage], "return": Dict[str, Any]}
    FakeChatGenerator.run = component.output_types(replies=List[ChatMessage])(FakeChatGenerator.run)
    FakeChatGenerator = component(FakeChatGenerator)

    store = InMemoryDocumentStore()
    store.write_documents([Document(content="Dizziness when standing is often orthostatic.")])
    pipeline = Pipeline()
    pipeline.add_component("retriever", InMemoryBM25Retriever(document_store=store, top_k=1))
    pipeline.add_component("prompt", ChatPromptBuilder(template=[ChatMessage.from_user("{% for d in documents %}{{ d.content }}{% endfor %} {{ question }}")], required_variables="*"))
    pipeline.add_component("llm", FakeChatGenerator())
    pipeline.connect("retriever.documents", "prompt.documents")
    pipeline.connect("prompt.prompt", "llm.messages")
    pipeline.run({"retriever": {"query": "dizzy when standing"}, "prompt": {"question": "Why am I dizzy?"}})
    events = spans(api)
    assert one(events, kind="retrieval")["retrieval"]["documents"]
    llm = one(events, kind="llm")
    assert llm["usage"] == {"input_tokens": 12, "output_tokens": 7} and llm["model"]["name"] == "fake-1"


def test_real_crewai_with_a_fake_llm(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("crewai")
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    instrument("crewai")
    from crewai import Agent, Crew, Task
    from crewai.llms.base_llm import BaseLLM
    from crewai.tools import BaseTool

    class FakeLLM(BaseLLM):
        def __init__(self) -> None:
            super().__init__(model="fake-model")
            self.calls = 0

        def call(self, messages: Any, tools: Any = None, callbacks: Any = None, available_functions: Any = None, **kwargs: Any) -> str:
            self.calls += 1
            if self.calls == 1:
                return 'Thought: look up slots\nAction: find_slots\nAction Input: {"specialty": "cardiology"}'
            return "Thought: I now know the final answer\nFinal Answer: Tuesday at 10:00 is free."

        def supports_function_calling(self) -> bool:
            return False

        def supports_stop_words(self) -> bool:
            return True

        def get_context_window_size(self) -> int:
            return 8192

    class FindSlots(BaseTool):
        name: str = "find_slots"
        description: str = "Find free consultation slots"

        def _run(self, specialty: str) -> str:
            return "Tuesday 10:00"

    agent = Agent(role="Booking assistant", goal="Book consultations", backstory="Halvia clinic", llm=FakeLLM(), tools=[FindSlots()])
    crew = Crew(agents=[agent], tasks=[Task(description="Find a cardiology slot", expected_output="A slot", agent=agent)])
    assert crew.kickoff(inputs={"patient": "P-1"}).raw == "Tuesday at 10:00 is free."
    events = spans(api)
    assert one(events, kind="tool")["tool"]["result"] == "Tuesday 10:00"
    assert one(events, kind="agent")["name"] == "Booking assistant"
