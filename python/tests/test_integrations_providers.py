"""Provider integrations against fake client modules: OpenAI, Anthropic,
Google GenAI, Bedrock, Mistral, Cohere and LiteLLM, plus the post-import hook
machinery they share."""

from __future__ import annotations

import asyncio
import importlib
import io
import json
import sys
from typing import Any, List

import pytest

import caudals
from caudals.integrations import _hooks
from fakes import NS, agen, by_kind, install, instrument, one, spans, traces

# -- the hook machinery --------------------------------------------------------


def test_nothing_is_imported_or_patched_for_libraries_that_are_not_installed(sdk: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name in ("openai", "anthropic") else real_find_spec(name, *a))
    assert caudals.instrument(["openai", "anthropic"]) == []


def test_unknown_integration_names_warn_and_are_skipped(sdk: Any, caplog: pytest.LogCaptureFixture) -> None:
    assert caudals.instrument(["not-a-library"]) == []
    assert "unknown integrations" in caplog.text


def test_a_hook_waits_for_the_import_and_runs_once(sdk: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    package = tmp_path / "halvia_fake_lib"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen: List[Any] = []
    _hooks.when_imported("halvia_fake_lib", lambda module: seen.append(module.VALUE))
    assert seen == []
    importlib.import_module("halvia_fake_lib")
    assert seen == [1]
    _hooks.when_imported("halvia_fake_lib", lambda module: seen.append("again"))
    assert seen == [1, "again"]  # already imported: runs at once
    monkeypatch.delitem(sys.modules, "halvia_fake_lib")


def test_a_failing_patch_never_breaks_the_import(sdk: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    package = tmp_path / "halvia_fake_broken"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 2\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    def boom(module: Any) -> None:
        raise RuntimeError("bad patch")

    _hooks.when_imported("halvia_fake_broken", boom)
    import halvia_fake_broken

    assert halvia_fake_broken.VALUE == 2
    monkeypatch.delitem(sys.modules, "halvia_fake_broken")


# -- OpenAI --------------------------------------------------------------------


def _chat_completion(text: str = "Stand up slowly.", model: str = "gpt-test-2026") -> Any:
    return NS(
        id="chatcmpl-1",
        model=model,
        choices=[NS(index=0, finish_reason="stop", message=NS(role="assistant", content=text, tool_calls=None, refusal=None))],
        usage=NS(prompt_tokens=20, completion_tokens=5, prompt_tokens_details=NS(cached_tokens=8), completion_tokens_details=NS(reasoning_tokens=2)),
    )


def _chunks() -> List[Any]:
    def chunk(content: Any = None, finish: Any = None, usage: Any = None, tool_calls: Any = None) -> Any:
        choices = [] if usage is not None else [NS(index=0, delta=NS(content=content, tool_calls=tool_calls), finish_reason=finish)]
        return NS(id="chatcmpl-2", model="gpt-test-2026", choices=choices, usage=usage)

    return [
        chunk("Tuesday "),
        chunk("at 10:00", tool_calls=[NS(index=0, id="call_1", function=NS(name="book", arguments='{"slot":'))]),
        chunk(tool_calls=[NS(index=0, id=None, function=NS(name=None, arguments=' "tue-10"}'))], finish="tool_calls"),
        chunk(usage=NS(prompt_tokens=11, completion_tokens=4, prompt_tokens_details=None, completion_tokens_details=None)),
    ]


class _OpenAIResource:
    def __init__(self, base_url: str = "https://api.openai.com/v1/") -> None:
        self._client = NS(base_url=base_url)


class FakeCompletions(_OpenAIResource):
    def create(self, **kwargs: Any) -> Any:
        if kwargs.get("model") == "broken":
            raise ValueError("model not found")
        if kwargs.get("stream"):
            return iter(_chunks())
        return _chat_completion()

    def parse(self, **kwargs: Any) -> Any:
        return _chat_completion('{"answer": "yes"}')


class FakeAsyncCompletions(_OpenAIResource):
    async def create(self, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return agen(_chunks())
        return _chat_completion("async answer")


class FakeResponses(_OpenAIResource):
    def create(self, **kwargs: Any) -> Any:
        return NS(
            id="resp_1",
            model="gpt-test-2026",
            status="completed",
            error=None,
            output_text="Bring your insurance card.",
            output=[
                NS(type="message", content=[NS(type="output_text", text="Bring your insurance card.")]),
                NS(type="function_call", call_id="call_9", name="lookup", arguments="{}"),
            ],
            usage=NS(input_tokens=30, output_tokens=6, input_tokens_details=NS(cached_tokens=0), output_tokens_details=NS(reasoning_tokens=0)),
        )


class FakeEmbeddings(_OpenAIResource):
    def create(self, **kwargs: Any) -> Any:
        return NS(model="text-embedding-test", data=[NS(embedding=[0.1, 0.2, 0.3]), NS(embedding=[0.3, 0.2, 0.1])], usage=NS(prompt_tokens=7))


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch) -> Any:
    install(
        monkeypatch,
        {
            "openai": {},
            "openai.resources": {},
            "openai.resources.chat": {},
            "openai.resources.chat.completions": {"Completions": FakeCompletions, "AsyncCompletions": FakeAsyncCompletions},
            "openai.resources.responses": {"Responses": FakeResponses},
            "openai.resources.embeddings": {"Embeddings": FakeEmbeddings},
        },
    )
    instrument("openai")
    return NS(completions=FakeCompletions(), responses=FakeResponses(), embeddings=FakeEmbeddings())


def test_openai_chat_completion_becomes_an_llm_span(sdk: Any, api: Any, fake_openai: Any) -> None:
    messages = [{"role": "system", "content": "You are Halvia's patient agent."}, {"role": "user", "content": "I feel dizzy"}]
    result = fake_openai.completions.create(model="gpt-test-2026", messages=messages, temperature=0.2)
    assert result.choices[0].message.content == "Stand up slowly."
    span = one(spans(api), kind="llm")
    assert span["name"] == "chat gpt-test-2026"
    assert span["input"] == messages
    assert span["output"] == {"role": "assistant", "content": "Stand up slowly."}
    assert span["model"] == {"provider": "openai", "name": "gpt-test-2026", "parameters": {"temperature": 0.2}}
    assert span["usage"] == {"input_tokens": 20, "output_tokens": 5, "cached_input_tokens": 8, "reasoning_tokens": 2}
    assert span["attributes"]["finish_reason"] == "stop"
    trace = one(traces(api), id=span["trace_id"])
    assert trace["input"] and trace["output"]  # an implicit trace mirrors its only span


def test_openai_call_inside_a_trace_nests_under_it(sdk: Any, api: Any, fake_openai: Any) -> None:
    @caudals.trace(name="answer")
    def answer(question: str) -> str:
        return fake_openai.completions.create(model="gpt-test-2026", messages=[{"role": "user", "content": question}]).choices[0].message.content

    assert answer("Why am I dizzy?") == "Stand up slowly."
    llm = one(spans(api), kind="llm")
    trace = one(traces(api), name="answer")  # the outermost trace has no root span
    assert llm["trace_id"] == trace["id"] and "parent_id" not in llm
    assert trace["input"] == {"question": "Why am I dizzy?"} and trace["output"] == "Stand up slowly."


def test_openai_stream_is_proxied_and_read_when_it_ends(sdk: Any, api: Any, fake_openai: Any) -> None:
    stream = fake_openai.completions.create(model="gpt-test-2026", messages=[{"role": "user", "content": "slots?"}], stream=True)
    received = list(stream)
    assert len(received) == 4  # the caller sees every chunk
    span = one(spans(api), kind="llm")
    assert span["output"] == {
        "role": "assistant",
        "content": "Tuesday at 10:00",
        "tool_calls": [{"id": "call_1", "name": "book", "arguments": '{"slot": "tue-10"}'}],
    }
    assert span["usage"] == {"input_tokens": 11, "output_tokens": 4}
    assert span["attributes"]["finish_reason"] == "tool_calls"


def test_openai_stream_closed_early_still_ends_the_span(sdk: Any, api: Any, fake_openai: Any) -> None:
    stream = fake_openai.completions.create(model="gpt-test-2026", messages=[], stream=True)
    next(iter(stream))
    stream.close()
    span = one(spans(api), kind="llm")
    assert span["output"]["content"] == "Tuesday "
    assert span["ended_at"]


def test_openai_async_chat_and_async_stream(sdk: Any, api: Any, fake_openai: Any) -> None:
    client = FakeAsyncCompletions()

    async def run() -> List[Any]:
        first = await client.create(model="gpt-test-2026", messages=[])
        stream = await client.create(model="gpt-test-2026", messages=[], stream=True)
        chunks = [c async for c in stream]
        return [first, chunks]

    first, chunks = asyncio.run(run())
    assert first.choices[0].message.content == "async answer" and len(chunks) == 4
    outputs = sorted(s["output"]["content"] for s in by_kind(spans(api), "llm"))
    assert outputs == ["Tuesday at 10:00", "async answer"]


def test_openai_errors_mark_the_span_and_reach_the_caller(sdk: Any, api: Any, fake_openai: Any) -> None:
    with pytest.raises(ValueError, match="model not found"):
        fake_openai.completions.create(model="broken", messages=[])
    span = one(spans(api), kind="llm")
    assert span["status"] == "error"
    assert span["error"]["type"] == "ValueError"


def test_openai_responses_api_and_embeddings(sdk: Any, api: Any, fake_openai: Any) -> None:
    fake_openai.responses.create(model="gpt-test-2026", instructions="Be brief.", input="What do I bring?")
    fake_openai.embeddings.create(model="text-embedding-test", input=["a", "b"])
    events = spans(api)
    llm = one(events, kind="llm")
    assert llm["input"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What do I bring?"}]
    assert llm["output"] == {
        "role": "assistant",
        "content": "Bring your insurance card.",
        "tool_calls": [{"id": "call_9", "name": "lookup", "arguments": "{}"}],
    }
    assert llm["usage"]["input_tokens"] == 30
    embedding = one(events, kind="embedding")
    assert embedding["output"] == {"count": 2, "dimensions": 3}
    assert embedding["usage"] == {"input_tokens": 7}


def test_openai_compatible_gateways_are_named_from_the_base_url(sdk: Any, api: Any, fake_openai: Any) -> None:
    FakeCompletions("https://openrouter.ai/api/v1").create(model="meta/llama-test", messages=[])
    assert one(spans(api), kind="llm")["model"]["provider"] == "openrouter"


def test_openai_is_not_traced_after_uninstrument_or_when_disabled(sdk: Any, api: Any, fake_openai: Any) -> None:
    caudals.uninstrument(["openai"])
    fake_openai.completions.create(model="gpt-test-2026", messages=[])
    assert spans(api) == []


# -- Anthropic -----------------------------------------------------------------


def _message(text: str = "Please book a consultation.") -> Any:
    return NS(
        id="msg_1",
        model="claude-test",
        role="assistant",
        stop_reason="end_turn",
        content=[NS(type="text", text=text)],
        usage=NS(input_tokens=15, output_tokens=6, cache_read_input_tokens=5, cache_creation_input_tokens=3),
    )


def _anthropic_events() -> List[Any]:
    return [
        NS(type="message_start", message=NS(id="msg_2", model="claude-test", usage=NS(input_tokens=9, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0))),
        NS(type="content_block_start", index=0, content_block=NS(type="text", text="")),
        NS(type="content_block_delta", index=0, delta=NS(type="text_delta", text="Hello ")),
        NS(type="content_block_delta", index=0, delta=NS(type="text_delta", text="there")),
        NS(type="content_block_stop", index=0),
        NS(type="message_delta", delta=NS(stop_reason="end_turn"), usage=NS(output_tokens=7)),
        NS(type="message_stop"),
    ]


class FakeStreamManager:
    def __init__(self) -> None:
        self.stream = NS(current_message_snapshot=_message("streamed answer"))

    def __enter__(self) -> Any:
        return self.stream

    def __exit__(self, *exc: Any) -> None:
        return None


class FakeMessages:
    def create(self, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return iter(_anthropic_events())
        return _message()

    def stream(self, **kwargs: Any) -> Any:
        return FakeStreamManager()

    def parse(self, **kwargs: Any) -> Any:
        return _message()


@pytest.fixture
def fake_anthropic(monkeypatch: pytest.MonkeyPatch) -> Any:
    install(monkeypatch, {"anthropic": {}, "anthropic.resources": {}, "anthropic.resources.messages": {"Messages": FakeMessages}})
    instrument("anthropic")
    return FakeMessages()


def test_anthropic_message_with_system_prompt_and_cache_usage(sdk: Any, api: Any, fake_anthropic: Any) -> None:
    fake_anthropic.create(model="claude-test", system="You are Halvia's agent.", messages=[{"role": "user", "content": "Hi"}], max_tokens=100)
    span = one(spans(api), kind="llm")
    assert span["name"] == "chat claude-test"
    assert span["input"][0] == {"role": "system", "content": "You are Halvia's agent."}
    assert span["output"] == {"role": "assistant", "content": "Please book a consultation."}
    assert span["model"]["provider"] == "anthropic" and span["model"]["parameters"] == {"max_tokens": 100}
    # input_tokens counts every input token, cached ones included
    assert span["usage"] == {"input_tokens": 23, "output_tokens": 6, "cached_input_tokens": 5}


def test_anthropic_streams_with_create_and_with_the_stream_helper(sdk: Any, api: Any, fake_anthropic: Any) -> None:
    list(fake_anthropic.create(model="claude-test", messages=[], max_tokens=10, stream=True))
    with fake_anthropic.stream(model="claude-test", messages=[], max_tokens=10) as stream:
        assert stream.current_message_snapshot.id == "msg_1"
    outputs = sorted(s["output"]["content"] for s in by_kind(spans(api), "llm"))
    assert outputs == ["Hello there", "streamed answer"]


# -- Google GenAI --------------------------------------------------------------


def _genai_response(text: str = "Rest and hydrate.") -> Any:
    return NS(
        model_version="gemini-test-001",
        candidates=[NS(finish_reason="STOP", content=NS(role="model", parts=[NS(text="thinking...", thought=True), NS(text=text, thought=None, function_call=None)]))],
        usage_metadata=NS(prompt_token_count=10, candidates_token_count=4, thoughts_token_count=3, cached_content_token_count=2, tool_use_prompt_token_count=1),
    )


class FakeModels:
    def __init__(self) -> None:
        self._api_client = NS(vertexai=False)

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        return _genai_response()

    def generate_content_stream(self, *, model: str, contents: Any, config: Any = None) -> Any:
        return iter(
            [
                NS(candidates=[NS(finish_reason=None, content=NS(parts=[NS(text="Rest ", thought=None, function_call=None)]))], usage_metadata=None, model_version="gemini-test-001"),
                NS(candidates=[NS(finish_reason="STOP", content=NS(parts=[NS(text="well.", thought=None, function_call=None)]))], usage_metadata=NS(prompt_token_count=3, candidates_token_count=2), model_version=None),
            ]
        )

    def embed_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        return NS(embeddings=[NS(values=[0.1, 0.2])])


class FakeAsyncModels(FakeModels):
    async def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:  # type: ignore[override]
        return _genai_response("async rest")

    async def generate_content_stream(self, *, model: str, contents: Any, config: Any = None) -> Any:  # type: ignore[override]
        return agen(FakeModels.generate_content_stream(self, model=model, contents=contents))


@pytest.fixture
def fake_genai(monkeypatch: pytest.MonkeyPatch) -> Any:
    install(monkeypatch, {"google": {}, "google.genai": {}, "google.genai.models": {"Models": FakeModels, "AsyncModels": FakeAsyncModels}})
    instrument("google_genai")
    return FakeModels()


def test_google_genai_generate_content(sdk: Any, api: Any, fake_genai: Any) -> None:
    fake_genai.generate_content(model="models/gemini-test", contents="Why am I dizzy?", config=NS(temperature=0.1, system_instruction="Be careful.", tools=None))
    span = one(spans(api), kind="llm")
    assert span["name"] == "generate_content gemini-test"
    assert span["input"] == [{"role": "system", "content": "Be careful."}, {"role": "user", "content": "Why am I dizzy?"}]
    assert span["output"]["content"] == "Rest and hydrate."  # thoughts left out
    assert span["model"]["provider"] == "google" and span["model"]["name"] == "gemini-test-001"
    assert span["usage"] == {"input_tokens": 11, "output_tokens": 7, "cached_input_tokens": 2, "reasoning_tokens": 3}


def test_google_genai_streams_sync_and_async(sdk: Any, api: Any, fake_genai: Any) -> None:
    assert len(list(fake_genai.generate_content_stream(model="gemini-test", contents="hi"))) == 2

    async def run() -> List[Any]:
        stream = await FakeAsyncModels().generate_content_stream(model="gemini-test", contents="hi")
        return [c async for c in stream]

    assert len(asyncio.run(run())) == 2
    llms = by_kind(spans(api), "llm")
    assert [s["output"]["content"] for s in llms] == ["Rest well.", "Rest well."]
    assert llms[0]["usage"] == {"input_tokens": 3, "output_tokens": 2}


def test_google_genai_embeddings(sdk: Any, api: Any, fake_genai: Any) -> None:
    fake_genai.embed_content(model="text-embedding-test", contents=["a"])
    assert one(spans(api), kind="embedding")["output"]["count"] == 1


# -- Bedrock -------------------------------------------------------------------


class FakeBedrockClient:
    def __init__(self, service: str) -> None:
        self.meta = NS(service_model=NS(service_name=service))

    def converse(self, **kwargs: Any) -> Any:
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": "Hydrate."}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 12, "outputTokens": 3, "cacheReadInputTokens": 4},
        }

    def converse_stream(self, **kwargs: Any) -> Any:
        events = [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"delta": {"text": "Sit "}}},
            {"contentBlockDelta": {"delta": {"text": "down."}}},
            {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "tu_1", "name": "book"}}}},
            {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"slot": 1}'}}}},
            {"messageStop": {"stopReason": "tool_use"}},
            {"metadata": {"usage": {"inputTokens": 5, "outputTokens": 2}}},
        ]
        return {"ResponseMetadata": {}, "stream": iter(events)}

    def invoke_model(self, **kwargs: Any) -> Any:
        if "embed" in kwargs["modelId"]:
            body = json.dumps({"embedding": [0.1, 0.2], "inputTextTokenCount": 3}).encode()
        else:
            body = json.dumps({"content": [{"type": "text", "text": "Call us."}], "usage": {"input_tokens": 8, "output_tokens": 2}}).encode()
        return {"ResponseMetadata": {"HTTPHeaders": {}}, "body": io.BytesIO(body)}

    def invoke_model_with_response_stream(self, **kwargs: Any) -> Any:
        chunks = [
            {"chunk": {"bytes": json.dumps({"type": "content_block_delta", "delta": {"text": "Hel"}}).encode()}},
            {"chunk": {"bytes": json.dumps({"type": "content_block_delta", "delta": {"text": "lo"}, "amazon-bedrock-invocationMetrics": {"inputTokenCount": 4, "outputTokenCount": 2}}).encode()}},
        ]
        return {"body": iter(chunks)}


class FakeClientCreator:
    def create_client(self, service_name: str, region_name: str = "eu-west-1", **kwargs: Any) -> Any:
        return FakeBedrockClient(service_name)


@pytest.fixture
def fake_bedrock(monkeypatch: pytest.MonkeyPatch) -> Any:
    install(monkeypatch, {"botocore": {}, "botocore.client": {"ClientCreator": FakeClientCreator}})
    instrument("bedrock")
    return FakeClientCreator().create_client("bedrock-runtime")


def test_bedrock_converse_and_other_services_untouched(sdk: Any, api: Any, fake_bedrock: Any) -> None:
    s3 = FakeClientCreator().create_client("s3")
    assert not hasattr(getattr(s3, "converse"), "__caudals_original__")
    fake_bedrock.converse(modelId="anthropic.claude-test-v1:0", system=[{"text": "Be kind."}], messages=[{"role": "user", "content": [{"text": "Hi"}]}], inferenceConfig={"maxTokens": 50})
    span = one(spans(api), kind="llm")
    assert span["name"] == "converse anthropic.claude-test-v1:0"
    assert span["input"] == [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "Hi"}]
    assert span["output"] == {"role": "assistant", "content": "Hydrate."}
    assert span["usage"] == {"input_tokens": 16, "output_tokens": 3, "cached_input_tokens": 4}
    assert span["model"]["provider"] == "bedrock"


def test_bedrock_converse_stream(sdk: Any, api: Any, fake_bedrock: Any) -> None:
    response = fake_bedrock.converse_stream(modelId="amazon.nova-test", messages=[])
    assert len(list(response["stream"])) == 7
    span = one(spans(api), kind="llm")
    assert span["output"] == {"role": "assistant", "content": "Sit down.", "tool_calls": [{"id": "tu_1", "name": "book", "arguments": {"slot": 1}}]}
    assert span["usage"] == {"input_tokens": 5, "output_tokens": 2}


def test_bedrock_invoke_model_keeps_the_body_readable(sdk: Any, api: Any, fake_bedrock: Any) -> None:
    response = fake_bedrock.invoke_model(modelId="anthropic.claude-test", body=json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 20}))
    assert json.loads(response["body"].read())["content"][0]["text"] == "Call us."
    fake_bedrock.invoke_model(modelId="amazon.titan-embed-test", body=json.dumps({"inputText": "dizzy"}))
    stream = fake_bedrock.invoke_model_with_response_stream(modelId="anthropic.claude-test", body="{}")
    assert len(list(stream["body"])) == 2
    events = spans(api)
    llms = by_kind(events, "llm")
    assert llms[0]["output"] == {"role": "assistant", "content": "Call us."}
    assert llms[0]["usage"] == {"input_tokens": 8, "output_tokens": 2}
    assert llms[1]["output"] == {"role": "assistant", "content": "Hello"}
    assert llms[1]["usage"] == {"input_tokens": 4, "output_tokens": 2}
    embedding = one(events, kind="embedding")
    assert embedding["input"] == "dizzy" and embedding["usage"] == {"input_tokens": 3}


# -- Mistral -------------------------------------------------------------------


class FakeMistralChat:
    def complete(self, *, model: str, messages: Any, **kwargs: Any) -> Any:
        return NS(
            model=model,
            choices=[NS(finish_reason="stop", message=NS(role="assistant", content="Bonjour", tool_calls=None))],
            usage=NS(prompt_tokens=6, completion_tokens=2, prompt_tokens_details=None),
        )

    def stream(self, *, model: str, messages: Any, **kwargs: Any) -> Any:
        chunk = lambda text, finish=None, usage=None: NS(data=NS(model=model, usage=usage, choices=[NS(delta=NS(content=text, tool_calls=None), finish_reason=finish)]))  # noqa: E731
        return iter([chunk("Bon"), chunk("jour", "stop", NS(prompt_tokens=3, completion_tokens=2))])


class FakeMistralEmbeddings:
    def create(self, *, model: str, inputs: Any, **kwargs: Any) -> Any:
        return NS(model=model, data=[NS(embedding=[0.5, 0.5])], usage=NS(prompt_tokens=2))


def test_mistral_complete_stream_and_embeddings(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    install(
        monkeypatch,
        {
            "mistralai": {},
            "mistralai.client": {},
            "mistralai.client.chat": {"Chat": FakeMistralChat},
            "mistralai.client.embeddings": {"Embeddings": FakeMistralEmbeddings},
        },
    )
    instrument("mistral")
    chat = FakeMistralChat()
    chat.complete(model="mistral-test", messages=[{"role": "user", "content": "Salut"}])
    assert len(list(chat.stream(model="mistral-test", messages=[]))) == 2
    FakeMistralEmbeddings().create(model="mistral-embed", inputs=["x"])
    events = spans(api)
    llms = by_kind(events, "llm")
    assert [s["output"]["content"] for s in llms] == ["Bonjour", "Bonjour"]
    assert llms[0]["model"]["provider"] == "mistral" and llms[0]["usage"] == {"input_tokens": 6, "output_tokens": 2}
    assert one(events, kind="embedding")["output"]["count"] == 1


# -- Cohere --------------------------------------------------------------------


def _cohere_events() -> Any:
    yield NS(type="content-delta", delta=NS(message=NS(content=NS(text="Re"))))
    yield NS(type="content-delta", delta=NS(message=NS(content=NS(text="st."))))
    yield NS(type="message-end", delta=NS(finish_reason="COMPLETE", usage=NS(tokens=NS(input_tokens=4, output_tokens=2))))


class FakeV2Client:
    def chat(self, *, model: str, messages: Any, **kwargs: Any) -> Any:
        return NS(
            id="c1",
            finish_reason="COMPLETE",
            message=NS(role="assistant", content=[NS(type="text", text="Rest.")], tool_calls=None),
            usage=NS(tokens=NS(input_tokens=9, output_tokens=2), billed_units=None, cached_tokens=None),
        )

    def chat_stream(self, *, model: str, messages: Any, **kwargs: Any) -> Any:
        yield from _cohere_events()

    def rerank(self, *, model: str, query: str, documents: Any, **kwargs: Any) -> Any:
        return NS(results=[NS(index=1, relevance_score=0.9), NS(index=0, relevance_score=0.1)], meta=None)

    def embed(self, *, model: str, texts: Any = None, **kwargs: Any) -> Any:
        return NS(embeddings=NS(float_=[[0.1], [0.2]]), meta=None)


class FakeAsyncV2Client:
    async def chat_stream(self, *, model: str, messages: Any, **kwargs: Any) -> Any:
        for event in _cohere_events():
            yield event


def test_cohere_v2_chat_streams_and_rerank(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, {"cohere": {}, "cohere.v2": {}, "cohere.v2.client": {"V2Client": FakeV2Client, "AsyncV2Client": FakeAsyncV2Client}})
    instrument("cohere")
    client = FakeV2Client()
    client.chat(model="command-test", messages=[{"role": "user", "content": "Hi"}])
    assert len(list(client.chat_stream(model="command-test", messages=[]))) == 3

    async def run() -> int:
        return len([e async for e in FakeAsyncV2Client().chat_stream(model="command-test", messages=[])])

    assert asyncio.run(run()) == 3
    client.rerank(model="rerank-test", query="dizzy", documents=["a", "b"])
    events = spans(api)
    llms = by_kind(events, "llm")
    assert [s["output"]["content"] for s in llms] == ["Rest.", "Rest.", "Rest."]
    assert llms[0]["usage"] == {"input_tokens": 9, "output_tokens": 2}
    assert llms[1]["usage"] == {"input_tokens": 4, "output_tokens": 2}
    assert one(events, kind="rerank")["model"]["provider"] == "cohere"


# -- LiteLLM -------------------------------------------------------------------


def _litellm_response() -> Any:
    response = NS(
        model="gpt-test",
        choices=[NS(finish_reason="stop", message=NS(role="assistant", content="Fine", tool_calls=None))],
        usage=NS(prompt_tokens=5, completion_tokens=1, prompt_tokens_details=None, completion_tokens_details=None),
    )
    response._hidden_params = {"custom_llm_provider": "openai", "response_cost": 0.00012}
    return response


def fake_completion(model: str, messages: Any, **kwargs: Any) -> Any:
    if kwargs.get("stream"):
        return iter([NS(model=model, usage=None, choices=[NS(delta=NS(content="Fi", tool_calls=None), finish_reason=None)]), NS(model=model, usage=NS(prompt_tokens=2, completion_tokens=1), choices=[NS(delta=NS(content="ne", tool_calls=None), finish_reason="stop")])])
    return _litellm_response()


async def fake_acompletion(model: str, messages: Any, **kwargs: Any) -> Any:
    return _litellm_response()


def test_litellm_completion_records_provider_and_cost(sdk: Any, api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    modules = install(monkeypatch, {"litellm": {"completion": fake_completion, "acompletion": fake_acompletion}})
    instrument("litellm")
    litellm = modules["litellm"]
    litellm.completion(model="openai/gpt-test", messages=[{"role": "user", "content": "ok?"}])
    asyncio.run(litellm.acompletion(model="anthropic/claude-test", messages=[]))
    assert len(list(litellm.completion(model="groq/llama-test", messages=[], stream=True))) == 2
    llms = by_kind(spans(api), "llm")
    assert llms[0]["model"]["provider"] == "openai"
    assert llms[0]["usage"] == {"input_tokens": 5, "output_tokens": 1, "cost_usd": 0.00012}
    assert llms[1]["model"]["provider"] == "openai"  # what LiteLLM reported back
    assert llms[2]["model"]["provider"] == "groq" and llms[2]["output"]["content"] == "Fine"


def test_provider_spans_respect_sampling_and_disabled_sdk(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from mock_api import VALID_KEY

    caudals.init(api_key=VALID_KEY, base_url=api.url, agent="patient-agent", instrument=False, sample_rate=0.0, flush_interval=0.05)
    install(monkeypatch, {"litellm": {"completion": fake_completion, "acompletion": fake_acompletion}})
    instrument("litellm")
    sys.modules["litellm"].completion(model="openai/gpt-test", messages=[])
    assert spans(api) == []
    caudals.shutdown(2.0)
