"""Framework integrations against fake modules: LangChain and LangGraph, the
OpenAI Agents SDK, LlamaIndex, CrewAI, Pydantic AI, DSPy and Haystack. The
callbacks are driven the way each framework drives them."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any, Dict, List

import pytest

import caudals
from fakes import NS, by_kind, install, instrument, one, spans, traces

# -- LangChain and LangGraph -----------------------------------------------------


class FakeBaseCallbackHandler:
    pass


@pytest.fixture
def lc_handler(monkeypatch: pytest.MonkeyPatch) -> Any:
    hooks: List[Any] = []
    install(
        monkeypatch,
        {
            "langchain_core": {},
            "langchain_core.callbacks": {"BaseCallbackHandler": FakeBaseCallbackHandler},
            "langchain_core.tracers": {},
            "langchain_core.tracers.context": {
                "_configure_hooks": hooks,
                "register_configure_hook": lambda var, inheritable, *a: hooks.append((var, inheritable, None, None)),
            },
        },
    )
    instrument("langchain")
    assert len(hooks) == 1 and hooks[0][1] is True
    handler = hooks[0][0].get()
    assert isinstance(handler, FakeBaseCallbackHandler)
    handler._hooks = hooks
    return handler


def msg(kind: str, content: Any, **extra: Any) -> Any:
    return NS(type=kind, content=content, tool_calls=extra.get("tool_calls"), tool_call_id=extra.get("tool_call_id"), name=extra.get("name"))


def test_langgraph_run_becomes_agent_chain_llm_and_tool_spans(sdk: Any, api: Any, lc_handler: Any) -> None:
    h = lc_handler
    graph, node, route, llm, tools, tool = (uuid.uuid4() for _ in range(6))
    question = {"messages": [msg("human", "Book me a cardiologist")]}
    h.on_chain_start(None, question, run_id=graph, metadata={"thread_id": "conv-7", "user_id": "patient-42", "ls_integration": "langgraph"}, name="patient-graph")
    node_meta = {"thread_id": "conv-7", "ls_integration": "langgraph", "langgraph_node": "agent", "langgraph_step": 1}
    h.on_chain_start(None, question, run_id=node, parent_run_id=graph, metadata=node_meta, name="agent")
    h.on_chat_model_start(
        {"id": ["langchain", "chat_models", "openai", "ChatOpenAI"]},
        [[msg("system", "You are Halvia's agent."), msg("human", "Book me a cardiologist")]],
        run_id=llm,
        parent_run_id=node,
        invocation_params={"model": "gpt-test", "temperature": 0},
        metadata={**node_meta, "ls_provider": "openai", "ls_model_name": "gpt-test"},
    )
    call = {"id": "call_1", "name": "book_consultation", "args": {"specialty": "cardiology"}}
    ai = msg("ai", "", tool_calls=[call])
    ai.usage_metadata = {"input_tokens": 30, "output_tokens": 9, "input_token_details": {"cache_read": 10}, "output_token_details": {}}
    ai.response_metadata = {"model_name": "gpt-test-2026"}
    h.on_llm_end(NS(generations=[[NS(message=ai, text="")]], llm_output=None), run_id=llm)
    h.on_chain_start(None, {}, run_id=route, parent_run_id=node, metadata=node_meta, name="RunnableCallable")  # LangGraph routing: hidden
    h.on_chain_end({}, run_id=route)
    h.on_chain_end({"messages": [ai]}, run_id=node)
    tools_meta = {**node_meta, "langgraph_node": "tools", "langgraph_step": 2}
    h.on_chain_start(None, {"messages": [ai]}, run_id=tools, parent_run_id=graph, metadata=tools_meta, name="tools")
    h.on_tool_start({"name": "book_consultation"}, "{'specialty': 'cardiology'}", run_id=tool, parent_run_id=tools, inputs={"specialty": "cardiology"}, tool_call_id="call_1", metadata=tools_meta)
    h.on_tool_end(msg("tool", "Booked Tuesday 10:00", tool_call_id="call_1"), run_id=tool)
    h.on_chain_end({"messages": [msg("tool", "Booked Tuesday 10:00")]}, run_id=tools)
    answer = {"messages": [msg("human", "Book me a cardiologist"), ai, msg("ai", "You are booked for Tuesday at 10:00.")]}
    h.on_chain_end(answer, run_id=graph)

    events = spans(api)
    agent = one(events, kind="agent")
    assert agent["name"] == "patient-graph" and agent["agent"] == {"name": "patient-graph"}
    node_span = one(events, name="agent", kind="chain")
    tools_span = one(events, name="tools")
    assert node_span["parent_id"] == agent["id"] and tools_span["parent_id"] == agent["id"]
    assert node_span["attributes"] == {"langgraph_node": "agent", "langgraph_step": 1}
    llm_span = one(events, kind="llm")
    assert llm_span["parent_id"] == node_span["id"]
    assert llm_span["input"][0] == {"role": "system", "content": "You are Halvia's agent."}
    assert llm_span["output"]["tool_calls"] == [{"id": "call_1", "name": "book_consultation", "arguments": {"specialty": "cardiology"}}]
    assert llm_span["model"]["provider"] == "openai" and llm_span["model"]["name"] == "gpt-test"
    assert llm_span["usage"] == {"input_tokens": 30, "output_tokens": 9, "cached_input_tokens": 10}
    tool_span = one(events, kind="tool")
    assert tool_span["parent_id"] == tools_span["id"]
    assert tool_span["tool"]["name"] == "book_consultation" and tool_span["tool"]["call_id"] == "call_1"
    assert tool_span["tool"]["arguments"] == {"specialty": "cardiology"}
    assert not [e for e in events if e["name"] == "RunnableCallable"]
    trace = one(traces(api), id=agent["trace_id"])
    assert trace["session_id"] == "conv-7" and trace["user_id"] == "patient-42"


def test_langchain_runs_nest_under_caudals_trace_and_errors_are_kept(sdk: Any, api: Any, lc_handler: Any) -> None:
    h = lc_handler
    chain, retriever = uuid.uuid4(), uuid.uuid4()
    with caudals.trace(name="rag answer"):
        h.on_chain_start({"id": ["langchain", "RunnableSequence"]}, {"question": "dizzy?"}, run_id=chain)
        h.on_retriever_start({"name": "VectorStoreRetriever"}, "dizzy when standing", run_id=retriever, parent_run_id=chain)
        h.on_retriever_end([NS(page_content="Orthostatic hypotension...", metadata={"source": "dizziness.md"})], run_id=retriever)
        h.on_chain_error(RuntimeError("model unavailable"), run_id=chain)
    events = spans(api)
    retrieval = one(events, kind="retrieval")
    assert retrieval["retrieval"]["query"] == "dizzy when standing"
    assert retrieval["retrieval"]["documents"][0]["content"].startswith("Orthostatic")
    chain_span = one(events, name="RunnableSequence")
    assert chain_span["status"] == "error" and chain_span["error"]["message"] == "model unavailable"
    trace = one(traces(api), name="rag answer")
    assert chain_span["trace_id"] == trace["id"]


def test_langgraph_interrupts_are_not_errors_and_uninstrument_removes_the_hook(sdk: Any, api: Any, lc_handler: Any) -> None:
    run = uuid.uuid4()
    lc_handler.on_chain_start(None, {}, run_id=run, metadata={"ls_integration": "langgraph"}, name="patient-graph")

    class GraphInterrupt(Exception):
        pass

    lc_handler.on_chain_error(GraphInterrupt("waiting for the patient"), run_id=run)
    assert one(spans(api), name="patient-graph")["status"] == "ok"
    caudals.uninstrument(["langchain"])
    assert lc_handler._hooks == []


# -- OpenAI Agents SDK -------------------------------------------------------------


class FakeTracingProcessor:
    pass


@pytest.fixture
def agents_processor(monkeypatch: pytest.MonkeyPatch) -> Any:
    processors: List[Any] = []
    install(
        monkeypatch,
        {
            "agents": {"add_trace_processor": processors.append, "remove_trace_processor": processors.remove},
            "agents.tracing": {"TracingProcessor": FakeTracingProcessor},
        },
    )
    instrument("openai_agents")
    assert len(processors) == 1
    processors[0]._list = processors
    return processors[0]


def sdk_span(trace: Any, span_id: str, parent: Any, data: Any) -> Any:
    return NS(trace_id=trace.trace_id, span_id=span_id, parent_id=parent, span_data=data, error=None)


def test_agents_handoff_between_two_agents(sdk: Any, api: Any, agents_processor: Any) -> None:
    p = agents_processor
    trace = NS(trace_id="trace_" + "ab" * 16, name="Halvia triage", group_id="conv-9", metadata={"channel": "web"})
    p.on_trace_start(trace)
    triage = sdk_span(trace, "span_1", None, NS(type="agent", name="Triage", handoffs=["Booking"], tools=[], output_type="str"))
    p.on_span_start(triage)
    gen = sdk_span(
        trace,
        "span_2",
        "span_1",
        NS(
            type="generation",
            input=[{"role": "user", "content": "I need a cardiologist"}],
            output=[{"role": "assistant", "content": "Let me transfer you."}],
            model="gpt-test",
            model_config={"temperature": 0},
            usage={"input_tokens": 12, "output_tokens": 4},
        ),
    )
    p.on_span_start(gen)
    p.on_span_end(gen)
    handoff = sdk_span(trace, "span_3", "span_1", NS(type="handoff", from_agent="Triage", to_agent=None))
    p.on_span_start(handoff)
    handoff.span_data.to_agent = "Booking"  # known only when it ends
    p.on_span_end(handoff)
    p.on_span_end(triage)
    booking = sdk_span(trace, "span_4", None, NS(type="agent", name="Booking", handoffs=[], tools=["book_consultation"], output_type="str"))
    p.on_span_start(booking)
    tool = sdk_span(trace, "span_5", "span_4", NS(type="function", name="book_consultation", input='{"slot": "tue-10"}', output="booked", mcp_data=None))
    p.on_span_start(tool)
    p.on_function_tool_call_id(tool, "call_1")
    p.on_span_end(tool)
    final = sdk_span(
        trace,
        "span_6",
        "span_4",
        NS(type="generation", input=[{"role": "user", "content": "book it"}], output=[{"role": "assistant", "content": "Booked for Tuesday."}], model="gpt-test", model_config=None, usage=None),
    )
    p.on_span_start(final)
    p.on_span_end(final)
    p.on_span_end(booking)
    p.on_trace_end(trace)

    events = spans(api)
    triage_span = one(events, kind="agent", name="Triage")
    assert triage_span["agent"] == {"name": "Triage", "handoff_to": "Booking"}
    handoff_span = one(events, kind="handoff")
    assert handoff_span["name"] == "handoff Triage -> Booking" and handoff_span["parent_id"] == triage_span["id"]
    booking_span = one(events, kind="agent", name="Booking")
    tool_span = one(events, kind="tool")
    assert tool_span["parent_id"] == booking_span["id"]
    assert tool_span["tool"] == {"name": "book_consultation", "call_id": "call_1", "arguments": {"slot": "tue-10"}, "result": "booked"}
    first_llm = [s for s in by_kind(events, "llm") if s["parent_id"] == triage_span["id"]][0]
    assert first_llm["usage"] == {"input_tokens": 12, "output_tokens": 4} and first_llm["model"]["name"] == "gpt-test"
    ours = one(traces(api), name="Halvia triage")
    assert ours["id"] == "ab" * 16 and ours["session_id"] == "conv-9" and ours["metadata"] == {"channel": "web"}
    assert ours["input"] == [{"role": "user", "content": "I need a cardiologist"}]
    assert ours["output"] == "Booked for Tuesday."


def test_agents_run_inside_caudals_trace_gets_a_wrapper_span(sdk: Any, api: Any, agents_processor: Any) -> None:
    trace = NS(trace_id="trace_" + "cd" * 16, name="Agent workflow", group_id=None, metadata=None)
    with caudals.trace(name="ticket 77"):
        agents_processor.on_trace_start(trace)
        agent = sdk_span(trace, "s1", None, NS(type="agent", name="Triage", handoffs=[], tools=[], output_type=None))
        agents_processor.on_span_start(agent)
        agents_processor.on_span_end(agent)
        agents_processor.on_trace_end(trace)
    events = spans(api)
    wrapper = one(events, name="Agent workflow")
    assert one(events, name="Triage")["parent_id"] == wrapper["id"]
    assert wrapper["trace_id"] == one(traces(api), name="ticket 77")["id"]
    caudals.uninstrument(["openai_agents"])
    assert agents_processor._list == []


# -- LlamaIndex ----------------------------------------------------------------------


class FakeBaseSpanHandler:
    pass


class BaseQueryEngine:
    pass


class RetrieverQueryEngine(BaseQueryEngine):
    pass


class BaseRetriever:
    pass


class VectorIndexRetriever(BaseRetriever):
    pass


class BaseLLM:
    pass


class FakeOpenAILLM(BaseLLM):
    metadata = NS(model_name="gpt-test")
    temperature = 0.1


class CompactAndRefine:  # not a kept span: children attach to the nearest kept one
    pass


@pytest.fixture
def li_handler(monkeypatch: pytest.MonkeyPatch) -> Any:
    handlers: List[Any] = []
    dispatcher = NS(span_handlers=handlers, add_span_handler=handlers.append)
    install(
        monkeypatch,
        {
            "llama_index": {},
            "llama_index.core": {},
            "llama_index.core.instrumentation": {"get_dispatcher": lambda name=None: dispatcher},
            "llama_index.core.instrumentation.span_handlers": {"BaseSpanHandler": FakeBaseSpanHandler},
        },
    )
    instrument("llama_index")
    assert len(handlers) == 1
    handlers[0]._list = handlers
    return handlers[0]


def bound(**arguments: Any) -> Any:
    return NS(arguments=arguments)


def test_llama_index_query_with_retrieval_and_llm(sdk: Any, api: Any, li_handler: Any) -> None:
    h = li_handler
    q, r, s, llm = "RetrieverQueryEngine.query-1", "VectorIndexRetriever.retrieve-2", "CompactAndRefine.get_response-3", "FakeOpenAILLM.chat-4"
    h.span_enter(q, bound(str_or_query_bundle="Why am I dizzy?"), instance=RetrieverQueryEngine())
    h.span_enter(r, bound(str_or_query_bundle=NS(query_str="Why am I dizzy?")), instance=VectorIndexRetriever(), parent_id=q)
    node = NS(node=NS(node_id="n1", get_content=lambda: "Orthostatic hypotension...", metadata={"file_name": "dizziness.md"}), score=0.82)
    h.span_exit(r, bound(), instance=None, result=[node])
    h.span_enter(s, bound(query_str="Why am I dizzy?"), instance=CompactAndRefine(), parent_id=q)
    h.span_enter(llm, bound(messages=[NS(role=NS(value="user"), content="Context... Why am I dizzy?")]), instance=FakeOpenAILLM(), parent_id=s)
    result = NS(message=NS(role="assistant", content="Stand up slowly."), raw=NS(usage=NS(prompt_tokens=40, completion_tokens=6), model="gpt-test-2026"), additional_kwargs={})
    h.span_exit(llm, bound(), result=result)
    h.span_exit(s, bound(), result="Stand up slowly.")
    h.span_exit(q, bound(), result=NS(response="Stand up slowly.", source_nodes=[node]))

    events = spans(api)
    query = one(events, kind="chain")
    assert query["name"] == "RetrieverQueryEngine.query" and query["output"] == "Stand up slowly."
    retrieval = one(events, kind="retrieval")
    assert retrieval["parent_id"] == query["id"]
    assert retrieval["retrieval"]["documents"] == [{"content": "Orthostatic hypotension...", "id": "n1", "score": 0.82, "metadata": {"file_name": "dizziness.md"}, "source": "dizziness.md"}]
    llm_span = one(events, kind="llm")
    assert llm_span["parent_id"] == query["id"]  # CompactAndRefine is skipped
    assert llm_span["name"] == "chat gpt-test" and llm_span["usage"] == {"input_tokens": 40, "output_tokens": 6}
    assert llm_span["output"] == {"role": "assistant", "content": "Stand up slowly."}


def test_llama_index_dropped_spans_are_errors(sdk: Any, api: Any, li_handler: Any) -> None:
    li_handler.span_enter("RetrieverQueryEngine.query-9", bound(str_or_query_bundle="x"), instance=RetrieverQueryEngine())
    li_handler.span_drop("RetrieverQueryEngine.query-9", bound(), err=TimeoutError("vector store timed out"))
    span = one(spans(api), kind="chain")
    assert span["status"] == "error" and span["error"]["type"] == "TimeoutError"
    caudals.uninstrument(["llama_index"])
    assert li_handler._list == []


# -- CrewAI ----------------------------------------------------------------------------


class FakeCrewTool:
    name = "find_slots"

    def run(self, *args: Any, **kwargs: Any) -> str:
        return "Tuesday 10:00"


class FakeStructuredTool:
    name = "find_slots"

    def __init__(self, tool: FakeCrewTool) -> None:
        self.tool = tool

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> str:
        return self.tool.run(**input)


class FakeCrewAgent:
    def __init__(self, role: str) -> None:
        self.role = role
        self.goal = "Book consultations"
        self.llm = NS(model="gpt-test")
        self.tools = [FakeStructuredTool(FakeCrewTool())]

    def execute_task(self, task: Any, context: Any = None, tools: Any = None) -> str:
        slot = self.tools[0].invoke(input={"specialty": "cardiology"})
        return "Booked %s" % slot


class FakeCrewTask:
    def __init__(self, description: str, agent: FakeCrewAgent) -> None:
        self.description = description
        self.expected_output = "A booking"
        self.agent = agent
        self.name = None

    def execute_sync(self, agent: Any = None, context: Any = None, tools: Any = None) -> Any:
        return self._execute_core(agent or self.agent, context, tools)

    def _execute_core(self, agent: Any, context: Any, tools: Any) -> Any:
        return NS(raw=agent.execute_task(self))


class FakeCrew:
    def __init__(self, agents: List[Any], tasks: List[Any]) -> None:
        self.agents = agents
        self.tasks = tasks
        self.name = "booking crew"
        self.process = NS(value="sequential")

    def kickoff(self, inputs: Any = None) -> Any:
        outputs = [task.execute_sync() for task in self.tasks]
        return NS(raw=outputs[-1].raw, token_usage=NS(prompt_tokens=10, completion_tokens=2, cached_prompt_tokens=0, total_tokens=12))


def test_crewai_crew_tasks_agents_and_tools(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    install(
        monkeypatch,
        {
            "crewai": {"Crew": FakeCrew, "Task": FakeCrewTask, "Agent": FakeCrewAgent},
            "crewai.tools": {},
            "crewai.tools.base_tool": {"BaseTool": FakeCrewTool},
            "crewai.tools.structured_tool": {"CrewStructuredTool": FakeStructuredTool},
        },
    )
    instrument("crewai")
    agent = FakeCrewAgent("Booking assistant")
    crew = FakeCrew([agent], [FakeCrewTask("Find a cardiology slot", agent)])
    assert crew.kickoff(inputs={"patient": "P-1"}).raw == "Booked Tuesday 10:00"
    events = spans(api)
    crew_span = one(events, name="crew booking crew")
    task_span = one(events, name="task Find a cardiology slot")
    agent_span = one(events, kind="agent")
    tool_span = one(events, kind="tool")  # BaseTool.run inside invoke: one span
    assert task_span["parent_id"] == crew_span["id"] and agent_span["parent_id"] == task_span["id"]
    assert tool_span["parent_id"] == agent_span["id"]
    assert tool_span["tool"] == {"name": "find_slots", "arguments": {"specialty": "cardiology"}, "result": "Tuesday 10:00"}
    assert crew_span["input"] == {"patient": "P-1"} and crew_span["output"] == "Booked Tuesday 10:00"
    assert agent_span["agent"] == {"name": "Booking assistant"}


# -- Pydantic AI ---------------------------------------------------------------------------


class FakeAbstractAgent:
    async def run(self, user_prompt: Any = None, **kwargs: Any) -> Any:
        raise NotImplementedError

    def run_sync(self, user_prompt: Any = None, **kwargs: Any) -> Any:
        return asyncio.run(self.run(user_prompt, **kwargs))


class FakeFunctionToolset:
    async def call_tool(self, name: str, tool_args: Dict[str, Any], ctx: Any, tool: Any) -> Any:
        return "Tuesday 10:00"


class FakePydanticAgent(FakeAbstractAgent):
    def __init__(self) -> None:
        self.name = "booking"
        self.model = NS(model_name="gpt-test")
        self.toolset = FakeFunctionToolset()

    async def run(self, user_prompt: Any = None, **kwargs: Any) -> Any:
        slot = await self.toolset.call_tool("find_slots", {"specialty": "cardiology"}, NS(tool_call_id="call_7"), None)
        return NS(output="Booked %s" % slot, usage=NS(input_tokens=20, output_tokens=5, requests=2))

    def run_stream(self, user_prompt: Any = None, **kwargs: Any) -> Any:
        agent = self

        @contextlib.asynccontextmanager
        async def stream() -> Any:
            result = await agent.run(user_prompt)
            yield NS(result=result, response=NS(text=result.output), usage=result.usage)

        return stream()


def test_pydantic_ai_runs_and_tools(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    install(
        monkeypatch,
        {
            "pydantic_ai": {"Agent": FakePydanticAgent},
            "pydantic_ai.agent": {},
            "pydantic_ai.agent.abstract": {"AbstractAgent": FakeAbstractAgent},
            "pydantic_ai.toolsets": {},
            "pydantic_ai.toolsets.function": {"FunctionToolset": FakeFunctionToolset},
        },
    )
    instrument("pydantic_ai")
    agent = FakePydanticAgent()
    assert agent.run_sync("Book a cardiologist").output == "Booked Tuesday 10:00"

    async def streamed() -> Any:
        async with agent.run_stream("Again") as stream:
            return stream.result.output

    assert asyncio.run(streamed()) == "Booked Tuesday 10:00"
    events = spans(api)
    agents = by_kind(events, "agent")
    assert len(agents) == 2  # one per run: AbstractAgent.run and Agent.run do not double up
    assert agents[0]["name"] == "booking" and agents[0]["input"] == "Book a cardiologist"
    assert agents[0]["output"] == "Booked Tuesday 10:00" and agents[1]["output"] == "Booked Tuesday 10:00"
    assert agents[0]["attributes"]["usage"] == {"input_tokens": 20, "output_tokens": 5, "requests": 2}
    tools = by_kind(events, "tool")
    assert {t["parent_id"] for t in tools} == {a["id"] for a in agents}
    assert tools[0]["tool"]["call_id"] == "call_7"


# -- DSPy ------------------------------------------------------------------------------------


class FakeBaseCallback:
    pass


class Predict:
    pass


class ReAct:
    pass


@pytest.fixture
def dspy_callback(monkeypatch: pytest.MonkeyPatch) -> Any:
    registered: List[Any] = []
    install(
        monkeypatch,
        {
            "dspy": {},
            "dspy.utils": {},
            "dspy.utils.callback": {
                "BaseCallback": FakeBaseCallback,
                "register_callback": registered.append,
                "unregister_callback": registered.remove,
            },
        },
    )
    instrument("dspy")
    assert len(registered) == 1
    registered[0]._list = registered
    return registered[0]


def test_dspy_modules_lm_calls_and_tools(sdk: Any, api: Any, dspy_callback: Any) -> None:
    cb = dspy_callback
    cb.on_module_start("m1", ReAct(), {"args": [], "kwargs": {"question": "Why am I dizzy?"}})
    cb.on_module_start("m2", Predict(), {"question": "Why am I dizzy?"})
    cb.on_lm_start("l1", NS(model="openai/gpt-test", kwargs={"temperature": 0.0}), {"messages": [{"role": "user", "content": "Why am I dizzy?"}]})
    cb.on_lm_end(
        "l1",
        NS(text="[[ ## answer ## ]] Stand up slowly.", usage=NS(input_tokens=25, output_tokens=8, cache_read_tokens=None, reasoning_tokens=None), finish_reason="stop", tool_calls=None, message=None),
    )
    cb.on_module_end("m2", NS(_store={"answer": "Stand up slowly."}))
    cb.on_tool_start("t1", NS(name="find_slots"), {"kwargs": {"specialty": "cardiology"}})
    cb.on_tool_end("t1", "Tuesday 10:00")
    cb.on_module_end("m1", NS(_store={"answer": "Stand up slowly."}))
    events = spans(api)
    react = one(events, kind="agent")
    assert react["name"] == "ReAct" and react["input"] == {"question": "Why am I dizzy?"}
    predict = one(events, name="Predict")
    assert predict["parent_id"] == react["id"] and predict["output"] == {"answer": "Stand up slowly."}
    llm = one(events, kind="llm")
    assert llm["parent_id"] == predict["id"]
    assert llm["model"] == {"name": "gpt-test", "provider": "openai", "parameters": {"temperature": 0.0}}
    assert llm["usage"] == {"input_tokens": 25, "output_tokens": 8}
    tool = one(events, kind="tool")
    assert tool["parent_id"] == react["id"] and tool["tool"]["result"] == "Tuesday 10:00"
    caudals.uninstrument(["dspy"])
    assert cb._list == []


def test_dspy_lm_errors_close_the_span(sdk: Any, api: Any, dspy_callback: Any) -> None:
    dspy_callback.on_lm_start("l2", NS(model="gpt-test", kwargs={}), {"prompt": "hi"})
    dspy_callback.on_lm_end("l2", None, exception=ConnectionError("provider down"))
    span = one(spans(api), kind="llm")
    assert span["status"] == "error" and span["input"] == "hi"


# -- Haystack -----------------------------------------------------------------------------------


class FakeHaystackTracer:
    pass


class NullTracer(FakeHaystackTracer):
    pass


def haystack_modules(monkeypatch: pytest.MonkeyPatch, current: Any = None) -> Any:
    proxy = NS(actual_tracer=current or NullTracer(), is_content_tracing_enabled=False)

    def enable(tracer: Any) -> None:
        proxy.actual_tracer = tracer

    def disable() -> None:
        proxy.actual_tracer = NullTracer()

    install(
        monkeypatch,
        {
            "haystack": {},
            "haystack.tracing": {
                "Tracer": FakeHaystackTracer,
                "tracer": proxy,
                "enable_tracing": enable,
                "disable_tracing": disable,
                "is_tracing_enabled": lambda: not isinstance(proxy.actual_tracer, NullTracer),
            },
        },
    )
    return proxy


def test_haystack_pipeline_components_by_type(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = haystack_modules(monkeypatch)
    instrument("haystack")
    tracer = proxy.actual_tracer
    assert type(tracer).__name__ == "CaudalsHaystackTracer"
    document = NS(id="d1", content="Orthostatic hypotension...", meta={"file_name": "dizziness.md"}, score=0.7)
    reply = NS(
        role=NS(value="assistant"),
        text="Stand up slowly.",
        tool_calls=[],
        tool_call_results=[],
        meta={"model": "gpt-test-2026", "usage": {"prompt_tokens": 30, "completion_tokens": 5}},
    )
    with tracer.trace("haystack.pipeline.run", tags={"haystack.pipeline.input_data": {"retriever": {"query": "dizzy"}}}) as pipeline:
        with tracer.trace("haystack.component.run", tags={"haystack.component.name": "retriever", "haystack.component.type": "InMemoryBM25Retriever"}, parent_span=pipeline) as retriever:
            retriever.set_content_tag("haystack.component.input", {"query": "dizzy"})
            retriever.set_content_tag("haystack.component.output", {"documents": [document]})
        with tracer.trace("haystack.component.run", tags={"haystack.component.name": "llm", "haystack.component.type": "OpenAIChatGenerator"}, parent_span=pipeline) as llm:
            assert tracer.current_span() is llm
            llm.set_content_tag("haystack.component.input", {"messages": [NS(role=NS(value="user"), text="Why dizzy?", tool_calls=[], tool_call_results=[])]})
            llm.set_content_tag("haystack.component.output", {"replies": [reply]})
            llm.set_tag("haystack.component.visits", 1)
        pipeline.set_content_tag("haystack.pipeline.output_data", {"llm": {"replies": [reply]}})
    events = spans(api)
    root = one(events, kind="chain")
    retrieval = one(events, kind="retrieval")
    assert retrieval["parent_id"] == root["id"] and retrieval["retrieval"]["query"] == "dizzy"
    assert retrieval["retrieval"]["documents"][0]["content"] == "Orthostatic hypotension..."
    llm_span = one(events, kind="llm")
    assert llm_span["input"] == [{"role": "user", "content": "Why dizzy?"}]
    assert llm_span["output"] == {"role": "assistant", "content": "Stand up slowly."}
    assert llm_span["model"] == {"provider": "openai", "name": "gpt-test-2026"}
    assert llm_span["usage"] == {"input_tokens": 30, "output_tokens": 5}
    assert llm_span["attributes"] == {"component.visits": 1}
    caudals.uninstrument(["haystack"])
    assert isinstance(proxy.actual_tracer, NullTracer)


def test_haystack_keeps_a_tracer_that_is_already_set(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    existing = FakeHaystackTracer()
    proxy = haystack_modules(monkeypatch, current=existing)
    instrument("haystack")
    assert proxy.actual_tracer is existing
    assert "already has a tracer" in caplog.text
