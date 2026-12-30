"""``caudals login``: a person approves this computer in the browser, and the
command line collects its key."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from . import _http
from ._client import CaudalsAPIError, CaudalsConnectionError, CaudalsError, _api_error, not_the_api
from ._config import config_path, write_config_file

_AGENTS = ("claude-code", "codex", "gemini-cli", "antigravity", "opencode", "grok-build", "github-copilot", "cursor")


def running_agent(env: Mapping[str, str]) -> str:
    """The coding agent that runs this command, so the approval page can name it."""
    for client, names in (
        ("claude-code", ("CLAUDECODE",)),
        ("codex", ("CODEX_SANDBOX", "CODEX_CI", "CODEX_THREAD_ID")),
        ("gemini-cli", ("GEMINI_CLI",)),
        ("antigravity", ("ANTIGRAVITY_AGENT",)),
        ("opencode", ("OPENCODE", "OPENCODE_CLIENT")),
        ("github-copilot", ("COPILOT_CLI", "COPILOT_AGENT_SESSION_ID")),
        ("cursor", ("CURSOR_AGENT",)),
    ):
        if any(env.get(name) for name in names):
            return client
    named = env.get("AI_AGENT", "").lower()
    return next((a for a in _AGENTS if named.startswith(a)), "cli")


def open_browser(url: str) -> None:
    """Best effort: the address is printed too, so without a screen, or over
    SSH, the person opens it on another computer."""
    if os.environ.get("SSH_CONNECTION"):
        return
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return
    try:
        webbrowser.open(url)
    except Exception:
        pass


def _post(base_url: str, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    data, headers = _http.encode_json(body)
    headers.update({"Accept": "application/json", "User-Agent": _http.USER_AGENT})
    try:
        resp = _http.send(lambda: _http.request("POST", base_url + path, headers=headers, body=data, timeout=30.0))
    except _http.TransportError as exc:
        raise CaudalsConnectionError("Could not reach %s: %s" % (base_url, exc)) from exc
    if not resp.ok:
        raise _api_error(resp)
    try:
        answer = resp.json()
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        raise CaudalsError(not_the_api(base_url))
    return answer


def _pending_path() -> Path:
    # Beside the config file, so a second `caudals login` continues the first.
    path = config_path()
    return path.with_name(path.name + ".login")


def _read_pending(base_url: str) -> Optional[Dict[str, Any]]:
    try:
        saved = json.loads(_pending_path().read_text(encoding="utf-8"))
        fresh = saved["base_url"] == base_url and saved["device_code"] and saved["expires_at"] > (time.time() + 5) * 1000
        return saved if fresh else None
    except Exception:
        return None


def approve_in_browser(base_url: str, tell: Callable[[str], None]) -> Tuple[str, str]:
    """Opens Caudals in the browser and waits until somebody approves this
    computer. Returns the key and the name of the organization."""

    def collect(request: Dict[str, Any]) -> Dict[str, Any]:
        return _post(base_url, "/v1/login/token", {"device_code": request["device_code"]})

    pending = _read_pending(base_url)
    answer = collect(pending) if pending else {"status": "expired"}
    if pending is None or answer["status"] == "expired":
        started = _post(base_url, "/v1/login", {"client": running_agent(os.environ)})
        page = str(started["verification_url"])
        if urllib.parse.urlsplit(page).scheme not in ("https", "http"):
            raise CaudalsError("The API answered with an address that is not a web page.")
        pending = {
            "base_url": base_url,
            "device_code": started["device_code"],
            "user_code": started["user_code"],
            "verification_url": page,
            "expires_at": int((time.time() + started["expires_in"]) * 1000),
            "interval": max(1, started["interval"]),
        }
        write_config_file(pending, _pending_path())
        open_browser(page)
        answer = {"status": "pending"}
    if answer["status"] == "pending":
        tell(
            "To connect this computer to Caudals, approve it on this page:\n\n  %s\n\nCheck that the page shows the code %s."
            % (pending["verification_url"], pending["user_code"])
        )
        tell("Waiting for the approval. If this stops before, run `caudals login` again to continue.")
    while answer["status"] == "pending" and time.time() * 1000 < pending["expires_at"]:
        time.sleep(pending["interval"])
        try:
            answer = collect(pending)
        except CaudalsConnectionError:
            pass  # a cut in the network does not end the wait
        except CaudalsAPIError as exc:
            if exc.status < 500 and exc.status != 429:
                raise
    try:
        _pending_path().unlink()
    except OSError:
        pass
    if answer["status"] == "approved" and answer.get("api_key"):
        return str(answer["api_key"]), str((answer.get("organization") or {}).get("name") or "Caudals")
    if answer["status"] == "denied":
        raise CaudalsError("The request was not approved, so nothing was saved.")
    raise CaudalsError("Nobody approved the request in time. Run `caudals login` again.")
