from __future__ import annotations

import io
import json
import os
import re
import stat
import subprocess
import sys
import time

import pytest

from caudals import _config, _http, _login, cli
from conftest import VALID_KEY

DATASET = "4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c"
EVALUATION = "c0ffee00-1111-4222-8333-444455556666"


@pytest.fixture
def run(api, capsys, monkeypatch):
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    def invoke(*argv, stdin=None, key=VALID_KEY):
        if stdin is not None:
            monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
        args = list(argv)
        if key and argv and argv[0] not in ("login", "logout"):
            args += ["--api-key", key]
        if argv and argv[0] != "logout":
            args += ["--base-url", api.url]
        code = cli.main(args)
        out, err = capsys.readouterr()
        return code, out, err

    return invoke


def test_help_and_version(capsys):
    assert cli.main(["--help"]) == 0
    assert "eval" in capsys.readouterr().out
    assert cli.main(["--version"]) == 0
    assert "caudals 0.3.2" in capsys.readouterr().out
    assert cli.main([]) == 2
    assert cli.main(["bogus"]) == 2


def test_console_script_runs():
    proc = subprocess.run([sys.executable, "-m", "caudals", "--help"], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "traces" in proc.stdout


def test_login_checks_the_key_and_saves_it_privately(run, api):
    code, out, err = run("login", "--api-key", "-", stdin=VALID_KEY + "\n", key=None)
    assert code == 0, err
    assert "Connected to Halvia" in err
    assert VALID_KEY not in err and VALID_KEY not in out
    path = _config.config_path()
    assert json.loads(path.read_text())["api_key"] == VALID_KEY
    assert json.loads(path.read_text())["base_url"] == api.url
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert api.calls("/v1/me")[0].headers["authorization"] == "Bearer " + VALID_KEY
    # later commands use the saved key
    code, out, _ = run("agents", key=None)
    assert code == 0 and "patient-agent" in out
    code, _, err = run("logout")
    assert code == 0 and not path.exists()


def test_login_rejects_a_bad_key(run):
    code, _, err = run("login", "--api-key", "-", stdin="caudals_sk_live_wrong\n", key=None)
    assert code == 3
    assert "401" in err
    assert not _config.config_path().exists()


@pytest.fixture
def opened(monkeypatch):
    pages = []
    monkeypatch.setattr(_login, "open_browser", pages.append)
    for name in ("CLAUDECODE", "AI_AGENT"):
        monkeypatch.delenv(name, raising=False)
    return pages


def test_login_opens_the_browser_and_waits_for_the_approval(run, api, opened, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    api.approvals = ["pending", "pending", "approved"]
    code, out, err = run("login", key=None)
    assert code == 0, err
    assert opened == ["https://app.caudals.com/approve/HLVT-2946"]
    assert opened[0] in err and "shows the code HLVT-2946" in err and "Connected to Halvia" in err
    assert VALID_KEY not in out + err and "device-" not in out + err
    started = api.calls("/v1/login")[0]
    assert started.body == {"client": "claude-code"} and "authorization" not in started.headers
    assert json.loads(_config.config_path().read_text())["api_key"] == VALID_KEY
    assert not _login._pending_path().exists()


def test_login_continues_a_request_and_replaces_an_expired_one(run, api, opened, monkeypatch):
    # The first one is cut while it waits, as a coding agent does with a slow command.
    def cut(seconds):
        raise KeyboardInterrupt

    api.approvals = ["pending"]
    with monkeypatch.context() as patch:
        patch.setattr(cli.time, "sleep", cut)
        try:
            run("login", key=None)
        except KeyboardInterrupt:
            pass
    pending = _login._pending_path()
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(pending).st_mode) == 0o600
    api.approvals = ["pending", "approved"]
    code, _, err = run("login", key=None)
    assert code == 0 and "HLVT-2946" in err
    assert len(opened) == 1 and len(api.calls("/v1/login")) == 1

    old = {"base_url": api.url, "device_code": "device-old", "user_code": "OLDC-2222", "verification_url": "https://app.caudals.com/approve/OLDC-2222"}
    pending.write_text(json.dumps({**old, "expires_at": (time.time() + 60) * 1000, "interval": 3}))
    api.approvals = ["expired", "approved"]
    code, _, err = run("login", key=None)
    assert code == 0 and "OLDC-2222" not in err
    assert len(api.calls("/v1/login")) == 2


def test_login_saves_nothing_when_it_is_not_approved(run, api, opened):
    api.approvals = ["denied"]
    api.fail("/v1/login/token", 503, times=4)
    code, _, err = run("login", key=None)
    assert code == 3 and "not approved" in err
    api.approvals = ["expired"]
    code, _, err = run("login", key=None)
    assert code == 3 and "in time" in err
    assert not _config.config_path().exists() and not _login._pending_path().exists()


@pytest.mark.parametrize(
    "env, client",
    [
        ({"CODEX_THREAD_ID": "1"}, "codex"),
        ({"GEMINI_CLI": "1"}, "gemini-cli"),
        ({"CURSOR_AGENT": "1", "CLAUDECODE": "1"}, "claude-code"),
        ({"AI_AGENT": "opencode_1.2"}, "opencode"),
        ({"AI_AGENT": "somebody-else"}, "cli"),
        ({}, "cli"),
    ],
)
def test_login_names_the_coding_agent(env, client):
    assert _login.running_agent(env) == client


def test_agents_table_and_json(run):
    code, out, _ = run("agents")
    assert code == 0
    lines = out.splitlines()
    assert lines[0].split()[:3] == ["SLUG", "NAME", "STATUS"]
    assert "patient-agent" in lines[1] and "79.0%" in lines[1]
    code, out, _ = run("agents", "--json")
    assert [a["slug"] for a in json.loads(out)] == ["patient-agent", "booking-agent"]


def test_datasets_list_pull_push(run, api, tmp_path):
    code, out, _ = run("datasets", "list", "--agent", "patient-agent")
    assert code == 0 and "Patient safety" in out
    target = tmp_path / "cases.jsonl"
    code, _, err = run("datasets", "pull", "Patient safety", "--agent", "patient-agent", "-o", str(target))
    assert code == 0 and "Wrote 4 cases" in err
    cases = [json.loads(line) for line in target.read_text().splitlines()]
    assert [c["key"] for c in cases] == ["C-101", "C-102", "C-112", "C-130"]
    code, out, _ = run("datasets", "pull", DATASET, "--version", "1")
    assert code == 0 and len(out.splitlines()) == 2
    cases.append({"key": "C-140", "input": {"messages": [{"role": "user", "content": "Do you sell medicines?"}]}})
    target.write_text("\n".join(json.dumps(c) for c in cases) + "\n")
    code, _, err = run("datasets", "push", DATASET, str(target), "-m", "Add C-140")
    assert code == 0 and "v3" in err and "5 cases" in err
    pushed = api.calls("/v1/datasets/%s/versions" % DATASET, "POST")[0].body
    assert pushed["message"] == "Add C-140" and len(pushed["cases"]) == 5


def test_datasets_push_creates_with_create(run, api, tmp_path):
    target = tmp_path / "new.jsonl"
    target.write_text(json.dumps({"key": "B-1", "input": {"messages": [{"role": "user", "content": "Hi"}]}}) + "\n\n")
    code, _, err = run("datasets", "push", "Booking basics", str(target), "-m", "First cases", "--agent", "booking-agent")
    assert code == 3 and "--create" in err
    code, _, err = run("datasets", "push", "Booking basics", str(target), "-m", "First cases", "--agent", "booking-agent", "--create")
    assert code == 0 and "Created dataset Booking basics" in err


def test_datasets_push_validates_the_file(run, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"key": "x", "input": {}}\n{oops\n')
    code, _, err = run("datasets", "push", DATASET, str(bad), "-m", "m")
    assert code == 2 and "line 2" in err
    code, _, err = run("datasets", "push", DATASET, str(tmp_path / "missing.jsonl"), "-m", "m")
    assert code == 2
    code, _, err = run("datasets", "push", DATASET, str(bad))
    assert code == 2  # -m is required


def test_datasets_push_reads_a_file_of_windows_and_refuses_what_is_not_text(run, api, tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"key": "C-140", "input": {"messages": []}}).encode() + b"\r\n")
    code, _, err = run("datasets", "push", DATASET, str(path), "-m", "From Windows")
    assert code == 0, err
    assert api.calls("/v1/datasets/%s/versions" % DATASET, "POST")[0].body["cases"][0]["key"] == "C-140"
    path.write_bytes(b'{"key": "\xff"}')
    code, _, err = run("datasets", "push", DATASET, str(path), "-m", "x")
    assert code == 2 and "not UTF-8" in err


def test_datasets_pull_to_a_place_it_cannot_write(run, tmp_path):
    code, _, err = run("datasets", "pull", DATASET, "-o", str(tmp_path / "nowhere" / "cases.jsonl"))
    assert code == 2 and "Cannot write" in err


def test_lists_show_dates_and_a_dash_for_what_is_missing(run):
    for command in (("agents",), ("datasets", "list"), ("evaluations", "list")):
        code, out, _ = run(*command)
        assert code == 0 and re.search(r"\b\d{4}-\d\d-\d\d\b", out) and not re.search(r"\dT\d", out)
        assert re.search(r"\dT\d", run(*command, "--json")[1])
    assert run("versions", "list", "--agent", "patient-agent")[1].splitlines()[1].split()[1] == "-"


@pytest.mark.parametrize("command", [("agents",), ("issues", "list"), ("results", EVALUATION), ("login", "--api-key", VALID_KEY), ("login",)])
def test_says_so_when_the_address_is_not_the_api(command, capsys, monkeypatch):
    monkeypatch.setattr(_http, "request", lambda *args, **kwargs: _http.Response(200, {}, b"<html>Welcome</html>"))
    key = () if command[0] == "login" else ("--api-key", VALID_KEY)
    assert cli.main([*command, *key, "--base-url", "https://caudals.example"]) == 3
    out, err = capsys.readouterr()
    assert "https://caudals.example did not answer with JSON, so it is not the Caudals API: check the base URL" in err
    assert not _config.config_path().exists()


def test_eval_run_without_wait_prints_the_id(run, api):
    code, out, err = run("eval", "run", "--agent", "patient-agent", "--dataset", "Patient safety")
    assert code == 0
    evaluation_id = out.strip()
    assert api.evaluations[evaluation_id]["mode"] == "remote"
    assert "Started evaluation" in err


def test_eval_run_waits_and_applies_the_bar(run, api):
    code, out, err = run("eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--min-pass-rate", "0.8", "--metric", "groundedness")
    assert code == 1
    assert "pass rate 50.0%" in out and "NOT MET" in out
    assert "Status: queued" in err and "Status: completed" in err
    body = api.calls("/v1/evaluations", "POST")[0].body
    assert body == {"agent": "patient-agent", "dataset": DATASET, "metrics": ["groundedness"], "mode": "remote"}
    code, out, _ = run("eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--min-pass-rate", "50%")
    assert code == 0 and "passed" in out
    code, out, _ = run("eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--wait", "--json")
    assert code == 0 and json.loads(out)["status"] == "completed"


def test_eval_run_still_running_at_the_timeout_fails_the_gate(run):
    code, _, err = run("eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--wait", "--timeout", "0")
    assert code == 1 and "is still queued" in err


def test_eval_run_usage_errors(run):
    assert run("eval", "run", "--agent", "patient-agent")[0] == 2
    assert run("eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--min-pass-rate", "2")[0] == 2
    assert run("eval")[0] == 2


def test_results(run):
    code, out, _ = run("results", EVALUATION)
    assert code == 0
    assert "pass rate 50.0%" in out
    assert "C-112" in out and "partial" in out and "groundedness" in out
    code, out, _ = run("results", EVALUATION, "--failed")
    assert "C-101" not in out and "C-130" in out
    code, out, _ = run("results", EVALUATION, "--json")
    assert len(json.loads(out)["results"]) == 4


def test_results_say_why_a_case_could_not_be_judged(run, monkeypatch):
    rows = [
        {"case_key": "C-1", "verdict": "error", "error": "TimeoutError: no answer in 30 s"},
        {"case_key": "C-2", "verdict": "error", "error": {"type": "TimeoutError", "message": "no answer in 40 s"}},
        {"case_key": "C-3", "verdict": "error"},
    ]
    monkeypatch.setattr(cli.Client, "list_results", lambda self, id: rows)
    code, out, _ = run("results", EVALUATION)
    assert code == 0
    assert "no answer in 30 s" in out and "no answer in 40 s" in out


def test_results_not_found(run):
    code, _, err = run("results", "00000000-0000-4000-8000-000000000000")
    assert code == 3 and "404 not_found" in err


def test_traces_tail(run, api):
    import caudals

    code, out, err = run("traces", "tail", "--agent", "patient-agent", "--max-polls", "1")
    assert code == 0
    assert "4bf92f3577b34da6a3ce929d0e0e4736" in out and "I get dizzy" in out
    caudals.init(api_key=VALID_KEY, base_url=api.url, agent="patient-agent", instrument=False)
    with caudals.trace("later", input="Can I book for tomorrow?"):
        pass
    caudals.flush(5.0)
    code, out, _ = run("traces", "tail", "--agent", "patient-agent", "--max-polls", "2", "--json")
    lines = [json.loads(line) for line in out.splitlines()]
    assert [t["name"] for t in lines] == ["answer", "later"]
    polls = [c for c in api.calls("/v1/traces") if c.query.get("order") == "asc"]
    assert polls and polls[-1].query["since"]


def piped(api, *argv):
    """Runs the command as `caudals … | true` does: nobody reads its output."""
    read, write = os.pipe()
    os.close(read)
    env = {**os.environ, "CAUDALS_API_KEY": VALID_KEY, "CAUDALS_BASE_URL": api.url}
    try:
        return subprocess.run([sys.executable, "-m", "caudals", *argv], stdout=write, stderr=subprocess.PIPE, text=True, env=env, timeout=60)
    finally:
        os.close(write)


@pytest.mark.skipif(sys.platform == "win32", reason="pipes break in another way there")
def test_a_command_ends_well_when_nobody_reads_its_output(api):
    done = piped(api, "agents")
    assert (done.returncode, done.stderr) == (0, "")
    tail = piped(api, "traces", "tail", "--agent", "patient-agent")
    assert tail.returncode == 0 and "Broken" not in tail.stderr
    # What it has to say with its exit code, it still says.
    bar = piped(api, "eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--min-pass-rate", "0.8", "--poll-interval", "0.01")
    assert bar.returncode == 1 and "Broken" not in bar.stderr


def test_no_key_is_an_auth_error(run):
    code, _, err = run("agents", key=None)
    assert code == 3 and "caudals login" in err


def test_network_error(capsys, sleeps):
    code = cli.main(["agents", "--api-key", VALID_KEY, "--base-url", "http://127.0.0.1:9"])
    assert code == 3
    assert "Could not reach" in capsys.readouterr().err


ISSUE = "5d6e7f80-1a2b-4c3d-8e4f-5a6b7c8d9e0f"


def test_lists_what_an_organization_has(run, api):
    code, out, err = run("issues", "list", "--agent", "patient-agent", "--open")
    assert code == 0, err
    assert "Offers a consultation on a public holiday" in out and "high" in out
    asked = api.calls("/v1/issues")[0]
    assert asked.query["agent"] == "patient-agent" and asked.query["status"] == "open"
    code, out, _ = run("issues", "list", "--json")
    assert code == 0 and [i["number"] for i in json.loads(out)] == [12, 15]
    code, out, _ = run("versions", "list", "--agent", "patient-agent")
    assert code == 0 and "production" in out.splitlines()[2]
    code, out, _ = run("topics", "list", "--agent", "patient-agent")
    assert code == 0 and "Change an appointment" in out and "214" in out
    assert run("metrics", "list")[0] == 0
    assert run("agents", "list")[1] == run("agents")[1]


def test_lists_ask_for_what_they_need(run):
    assert run("topics", "list")[0] == 2
    assert run("issues")[0] == 2
    assert run("issues", "list", "--status", "lost")[0] == 2
    code, _, err = run("alerts", "list", "--agent", "nobody")
    assert code == 3 and "404" in err


def test_an_issue_by_its_id_or_its_number(run, api):
    code, out, err = run("issues", "get", ISSUE)
    assert code == 0, err
    assert "patient-agent #12" in out and "Cause: It reads the timetable" in out
    code, _, err = run("issues", "close", "#12", "--agent", "patient-agent")
    assert code == 0 and "Closed" in err
    assert api.calls("/v1/issues")[0].query["number"] == "12"
    assert api.calls("/v1/issues/" + ISSUE, "PATCH")[0].body == {"status": "resolved"}
    code, _, err = run("issues", "get", "12")
    assert code == 2 and "--agent" in err
    assert run("issues", "get", "twelve")[0] == 2


def test_release_puts_a_version_live_only_when_it_meets_its_conditions(run, api):
    label = "/v1/agents/patient-agent/labels/production"
    code, out, err = run("release", "--agent", "patient-agent", "--version", "16")
    assert code == 1, err
    assert "missing" in out and "No critical issue open: 1 is open" in out and "cannot go live yet" in out
    code, out, _ = run("release", "--agent", "patient-agent", "--version", "15", "--check")
    assert code == 0 and "can go live" in out
    assert api.calls(label) == []
    code, out, _ = run("release", "--agent", "patient-agent", "--version", "15", "--json")
    assert code == 0 and json.loads(out)["released"] is True
    assert api.calls(label, "PUT")[0].body == {"version": 15}


def test_api_reaches_any_endpoint(run, api, tmp_path):
    code, out, err = run("api", "get", "agents/patient-agent/topics", "-q", "since=2026-12-01T00:00:00Z")
    assert code == 0, err
    assert json.loads(out)["data"][0]["number"] == 1
    assert api.calls("/v1/agents/patient-agent/topics")[0].query["since"] == "2026-12-01T00:00:00Z"
    code, out, _ = run("api", "GET", "/v1/issues?status=open", "--all")
    assert code == 0 and len(json.loads(out)["data"]) == 2 and api.calls("/v1/issues")[-1].query["status"] == "open"

    body = tmp_path / "alert.json"
    body.write_text('{"name": "Pass rate under 90%"}')
    for argv, stdin in ((["-d", body.read_text()], None), (["-d", "@%s" % body], None), (["-d", "-"], body.read_text())):
        code, out, err = run("api", "POST", "/agents/patient-agent/alerts", *argv, stdin=stdin)
        assert code == 0, err
        assert json.loads(out)["name"] == "Pass rate under 90%"
    assert [c.body for c in api.calls("/v1/agents/patient-agent/alerts", "POST")] == [{"name": "Pass rate under 90%"}] * 3

    code, out, _ = run("api", "DELETE", "/alerts/7f8091a2-3c4d-4e5f-8061-7c8d9e0f1a2b")
    assert code == 0 and out == ""


def test_api_sends_a_file_as_it_is(run, api, tmp_path):
    handbook = tmp_path / "handbook.PDF"
    handbook.write_bytes(b"%PDF-1.7 \x00\xff")
    code, out, err = run("api", "POST", "/documents/files", "--file", str(handbook), "-q", "name=handbook.pdf", "-q", "agent=patient-agent")
    assert code == 0, err
    assert json.loads(out)["status"] == "processing"
    sent = api.calls("/v1/documents/files")[0]
    assert sent.raw == b"%PDF-1.7 \x00\xff" and sent.headers["content-type"] == "application/pdf" and sent.query["name"] == "handbook.pdf"


def test_api_refuses_a_wrong_use(run, api):
    for argv in (("LOOK", "/agents"), ("GET", "/agents", "-d", "{}"), ("POST", "/agents", "-d", "{"), ("POST", "/agents", "--all"), ("GET", "/agents", "-q", "open"), ("POST", "/documents/files", "--file", "/nowhere.pdf")):
        assert run("api", *argv)[0] == 2, argv
    assert api.calls() == []


def test_run_is_eval_run(run, api):
    code, out, err = run("run", "--agent", "patient-agent", "--dataset", DATASET, "--wait", "--json")
    assert code == 0, err
    assert json.loads(out)["status"] == "completed"
