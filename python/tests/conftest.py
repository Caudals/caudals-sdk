from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable, List

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import caudals  # noqa: E402
from caudals import _http, _log, _sdk  # noqa: E402
from caudals.integrations import _hooks, _patch  # noqa: E402
from mock_api import VALID_KEY, MockAPI  # noqa: E402

ENV_VARS = (
    "CAUDALS_API_KEY",
    "CAUDALS_BASE_URL",
    "CAUDALS_AGENT",
    "CAUDALS_ENVIRONMENT",
    "CAUDALS_ENABLED",
    "CAUDALS_RELEASE",
    "CAUDALS_DEBUG",
    "CAUDALS_CONFIG",
    "XDG_CONFIG_HOME",
)


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    """No real key, config file or network reaches a test, retries do not wait,
    and every test starts with a fresh SDK and no patches."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CAUDALS_CONFIG", str(tmp_path / "caudals" / "config.json"))
    sleeps: List[float] = []
    monkeypatch.setattr(_http, "sleep", lambda seconds: sleeps.append(seconds))
    _sdk._reset_for_tests()
    _log.reset_warnings()
    yield sleeps
    caudals.uninstrument()
    _sdk._reset_for_tests()
    _patch.unwrap()
    _hooks.clear()


@pytest.fixture
def sleeps(isolated: List[float]) -> List[float]:
    return isolated


@pytest.fixture
def api() -> Any:
    server = MockAPI().start()
    yield server
    server.stop()


@pytest.fixture
def key() -> str:
    return VALID_KEY


@pytest.fixture
def sdk(api: MockAPI) -> Any:
    """The SDK pointed at the mock API, without auto-instrumentation."""
    instance = caudals.init(
        api_key=VALID_KEY,
        base_url=api.url,
        agent="patient-agent",
        instrument=False,
        flush_interval=0.05,
    )
    yield instance
    caudals.shutdown(2.0)


def flush_and_get(api: MockAPI, type_: str = None) -> List[dict]:
    assert caudals.flush(5.0), "events were left in the queue"
    return api.ingested(type_)


def wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()
