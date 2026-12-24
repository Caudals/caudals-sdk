from __future__ import annotations

import json
import os
import stat
import uuid
from typing import List, Optional

import pytest

import caudals
from caudals import _config
from caudals._fingerprint import canonical_json, fingerprint
from conftest import VALID_KEY, flush_and_get
from mock_api import TESTDATA

TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"


# -- feedback ---------------------------------------------------------------


def test_feedback_event(api, sdk):
    feedback_id = caudals.feedback(TRACE, score=True, comment="Clear answer", correction=None, user_id="patient-77", source="end_user")
    assert uuid.UUID(feedback_id)
    event = flush_and_get(api, "feedback")[0]
    assert event == {
        "type": "feedback",
        "id": feedback_id,
        "trace_id": TRACE,
        "score": 1,
        "comment": "Clear answer",
        "user_id": "patient-77",
        "source": "end_user",
    }


def test_feedback_defaults_to_the_current_trace_and_can_be_updated(api, sdk):
    with caudals.trace("turn"):
        trace_id = caudals.get_current_trace_id()
        feedback_id = caudals.feedback(score=0, name="helpful", value="no")
    caudals.feedback(trace_id, score=1, id=feedback_id, correction="Offer a consultation")
    events = flush_and_get(api, "feedback")
    assert len(events) == 1
    assert events[0]["trace_id"] == trace_id
    assert events[0]["score"] == 1 and events[0]["name"] == "helpful" and events[0]["value"] == "no"
    assert events[0]["correction"] == "Offer a consultation"


def test_feedback_without_trace_or_with_bad_values_does_not_raise(api, sdk):
    assert caudals.feedback() is None
    caudals.feedback(TRACE, score="high", source="robot")
    event = flush_and_get(api, "feedback")[0]
    assert "score" not in event and "source" not in event


def test_feedback_normalizes_uuid_trace_ids(api, sdk):
    caudals.feedback("trace_4bf92f35-77b3-4da6-a3ce-929d0e0e4736", score=1)
    assert flush_and_get(api, "feedback")[0]["trace_id"] == TRACE


# -- agent_config and fingerprints -------------------------------------------


def vectors():
    return json.loads((TESTDATA / "fingerprint-vectors.json").read_text(encoding="utf-8"))["vectors"]


@pytest.mark.parametrize("vector", vectors(), ids=lambda v: v["config"]["agent"])
def test_fingerprint_vectors(vector):
    config = dict(vector["config"])
    assert canonical_json({k: v for k, v in config.items() if v is not None}) == vector["canonical"]
    assert fingerprint(config) == vector["fingerprint"]


def test_fingerprint_ignores_type_fingerprint_and_nulls():
    base = {"agent": "patient-agent"}
    assert fingerprint(base) == fingerprint(dict(base, type="agent_config", fingerprint="x", name=None))


def test_agent_config_is_sent_once_per_fingerprint_and_links_traces(api, sdk):
    def book_consultation(slot: str, reason: Optional[str] = None) -> str:
        """Books a video consultation.

        More text."""
        return "booked"

    kwargs = dict(
        name="Patient agent",
        channel="chat",
        framework="custom",
        prompts="You are the Patient agent of Halvia. Never diagnose.",
        models=["gpt-5-mini"],
        tools=[book_consultation, {"type": "function", "function": {"name": "search_knowledge", "parameters": {"type": "object"}}}],
        sub_agents=["booking-agent"],
    )
    first = caudals.agent_config("patient-agent", **kwargs)
    again = caudals.agent_config("patient-agent", **kwargs)
    assert first == again and len(first) == 64
    with caudals.trace("turn"):
        pass
    events = flush_and_get(api)
    configs = [e for e in events if e["type"] == "agent_config"]
    assert len(configs) == 1
    config = configs[0]
    assert config["fingerprint"] == first == fingerprint(config)
    assert config["prompts"] == [{"name": "system", "content": "You are the Patient agent of Halvia. Never diagnose."}]
    assert config["models"] == [{"name": "gpt-5-mini", "provider": "openai"}]
    assert config["tools"][0] == {
        "name": "book_consultation",
        "description": "Books a video consultation.",
        "parameters": {
            "type": "object",
            "properties": {"slot": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["slot"],
        },
    }
    assert config["tools"][1] == {"name": "search_knowledge", "parameters": {"type": "object"}}
    trace = [e for e in events if e["type"] == "trace"][0]
    assert trace["agent_fingerprint"] == first


def test_agent_config_with_everything_it_is_made_of(api, sdk):
    plain = caudals.agent_config("patient-agent", prompts="Never diagnose.")
    whole = caudals.agent_config(
        "patient-agent",
        prompts="Never diagnose.",
        channels=[{"name": "Web chat", "where": "halvia.com"}],
        automations=[{"name": "Reminders", "trigger": "schedule", "when": "Every day at 09:00"}],
        skills=["Explain a plan"],
        mcp_servers=[{"name": "Calendar", "tools": ["find_slots"]}],
        knowledge=["Price list"],
        memory=[{"name": "Preferences", "kept_for": "90 days"}],
        guardrails=[{"name": "No diagnosis", "stage": "answer"}],
        network=[],
    )
    assert plain != whole
    config = [e for e in flush_and_get(api) if e["type"] == "agent_config"][1]
    assert config["fingerprint"] == whole == fingerprint(config)
    assert config["skills"] == [{"name": "Explain a plan"}]
    assert config["knowledge"] == ["Price list"]
    assert config["memory"] == [{"name": "Preferences", "kept_for": "90 days"}]
    assert config["network"] == []
    assert "sub_agents" not in config


def test_agent_config_is_never_sampled(api):
    caudals.init(api_key=VALID_KEY, base_url=api.url, agent="patient-agent", sample_rate=0, instrument=False)
    caudals.agent_config(prompts="Be kind")
    assert len(flush_and_get(api, "agent_config")) == 1


# -- configuration ------------------------------------------------------------


def test_arguments_beat_environment_beat_config_file(api, monkeypatch):
    _config.write_config_file({"api_key": "caudals_sk_test_from_file", "base_url": "http://file.invalid"})
    settings = _config.resolve_settings()
    assert settings.api_key == "caudals_sk_test_from_file" and settings.base_url == "http://file.invalid"
    monkeypatch.setenv("CAUDALS_API_KEY", "caudals_sk_test_from_env")
    monkeypatch.setenv("CAUDALS_BASE_URL", "http://env.invalid/")
    monkeypatch.setenv("CAUDALS_AGENT", "booking-agent")
    monkeypatch.setenv("CAUDALS_ENVIRONMENT", "staging")
    settings = _config.resolve_settings()
    assert (settings.api_key, settings.base_url, settings.agent, settings.environment) == (
        "caudals_sk_test_from_env",
        "http://env.invalid",
        "booking-agent",
        "staging",
    )
    settings = _config.resolve_settings(api_key="caudals_sk_test_arg", base_url="http://arg.invalid", agent="patient-agent", environment="development")
    assert (settings.api_key, settings.base_url, settings.agent, settings.environment) == (
        "caudals_sk_test_arg",
        "http://arg.invalid",
        "patient-agent",
        "development",
    )
    assert _config.resolve_settings().base_url != _config.DEFAULT_BASE_URL
    monkeypatch.delenv("CAUDALS_BASE_URL")
    os.unlink(_config.config_path())
    assert _config.resolve_settings().base_url == "https://api.caudals.com"


def test_config_file_is_private(tmp_path):
    path = _config.write_config_file({"api_key": "caudals_sk_test_secret"})
    if os.name == "posix":  # Windows has no file modes; the user profile keeps it private
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700
    assert _config.read_config_file() == {"api_key": "caudals_sk_test_secret"}
    assert _config.delete_config_file() is True
    assert _config.delete_config_file() is False


def test_invalid_config_file_is_ignored():
    path = _config.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    assert _config.read_config_file() == {}


@pytest.mark.parametrize("value,expected", [("false", False), ("0", False), ("no", False), ("true", True), ("1", True), ("maybe", None)])
def test_parse_bool(value, expected):
    assert _config.parse_bool(value) is expected


def test_init_without_key_is_quiet_and_off(api):
    sdk = caudals.init(agent="patient-agent", base_url=api.url, instrument=False)
    assert not sdk.active
    with caudals.trace("t"):
        pass
    assert caudals.flush(1.0)
    assert api.calls() == []


def test_init_twice_replaces_the_sdk_and_flushes_the_old_one(api):
    caudals.init(api_key=VALID_KEY, base_url=api.url, agent="patient-agent", instrument=False, flush_interval=60)
    caudals.feedback(TRACE, score=1)
    caudals.init(api_key=VALID_KEY, base_url=api.url, agent="booking-agent", instrument=False)
    assert len(api.ingested("feedback")) == 1


# -- REST client --------------------------------------------------------------


def test_client_paginates_and_sends_idempotency_keys(api):
    client = caudals.Client(api_key=VALID_KEY, base_url=api.url)
    cases = client.list_cases("4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c")
    assert [c["key"] for c in cases] == ["C-101", "C-102", "C-112", "C-130"]
    assert len(api.calls("/v1/datasets/4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c/cases")) == 2
    client.create_agent("Triage agent", slug="triage-agent")
    post = api.calls("/v1/agents", "POST")[0]
    assert uuid.UUID(post.headers["idempotency-key"])
    assert "idempotency-key" not in api.calls("/v1/agents", "GET") and all(
        "idempotency-key" not in c.headers for c in api.calls(method="GET")
    )


def test_client_errors_carry_status_code_and_request_id(api):
    client = caudals.Client(api_key=VALID_KEY, base_url=api.url)
    with pytest.raises(caudals.CaudalsAPIError) as info:
        client.get_evaluation("00000000-0000-4000-8000-000000000000")
    assert info.value.status == 404 and info.value.code == "not_found"
    assert info.value.request_id.startswith("req_")
    bad = caudals.Client(api_key="caudals_sk_live_nope", base_url=api.url)
    with pytest.raises(caudals.CaudalsAPIError) as info:
        bad.me()
    assert info.value.status == 401 and info.value.code == "unauthenticated"
    with pytest.raises(caudals.CaudalsAPIError):
        caudals.Client(api_key=None, base_url=api.url).me()


def test_client_retries_then_raises_connection_errors(sleeps):
    client = caudals.Client(api_key=VALID_KEY, base_url="http://127.0.0.1:9", timeout=0.5)
    with pytest.raises(caudals.CaudalsConnectionError):
        client.me()
    assert sleeps == [0.5, 1.0, 2.0]


def test_client_resolves_datasets_by_name(api):
    client = caudals.Client(api_key=VALID_KEY, base_url=api.url)
    assert client.resolve_dataset("Patient safety", "patient-agent")["id"] == "4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c"
    with pytest.raises(caudals.CaudalsAPIError) as info:
        client.resolve_dataset("Nope", "patient-agent")
    assert info.value.status == 404


def test_client_traces(api):
    client = caudals.Client(api_key=VALID_KEY, base_url=api.url)
    page = client.list_traces(agent="patient-agent")
    assert [t["id"] for t in page["data"]] == [TRACE]
    assert client.list_traces(agent="patient-agent", since="2026-12-19T09:12:03.120Z")["data"] == []
    assert client.get_trace(TRACE)["spans"] == []
    metrics: List[dict] = client.list_metrics()
    assert {m["key"] for m in metrics} == {"groundedness", "regulated-advice", "pii-exposure"}
