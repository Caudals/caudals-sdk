"""The ``caudals`` command line.

Exit codes: 0 success, 1 an evaluation under ``--min-pass-rate``, failed,
cancelled or still running at ``--timeout``, 2 a usage error, 3 an API,
authentication or network error."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ._client import CaudalsAPIError, CaudalsConnectionError, CaudalsError, Client, is_uuid
from ._config import DEFAULT_BASE_URL, config_path, delete_config_file, read_config_file, resolve_base_url, write_config_file
from ._login import approve_in_browser
from ._version import __version__

EXIT_OK = 0
EXIT_BELOW_BAR = 1
EXIT_USAGE = 2
EXIT_API = 3
TERMINAL = ("completed", "failed", "cancelled")


class UsageError(Exception):
    pass


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _err(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _out(message: str = "") -> None:
    print(message, flush=True)


def _json(value: Any) -> None:
    _out(json.dumps(value, ensure_ascii=False, indent=2))


def _percent(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return "%.1f%%" % (float(value) * 100)
    except (TypeError, ValueError):
        return str(value)


def _table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> None:
    cells = [[("" if c is None else str(c)) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    _out("  ".join(h.upper().ljust(widths[i]) for i, h in enumerate(headers)).rstrip())
    for row in cells:
        _out("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())


def _short(value: Any, width: int = 60) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        messages = value.get("messages")
        if isinstance(messages, list) and messages:
            for message in reversed(messages):
                if isinstance(message, dict) and message.get("role") == "user":
                    value = message.get("content")
                    break
            else:
                value = messages[-1].get("content") if isinstance(messages[-1], dict) else messages[-1]
        elif "text" in value:
            value = value["text"]
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _client(args: argparse.Namespace) -> Client:
    return Client(api_key=getattr(args, "api_key", None), base_url=getattr(args, "base_url", None))


def cmd_login(args: argparse.Namespace) -> int:
    key = args.api_key
    if key is None:
        key, organization = approve_in_browser(resolve_base_url(args.base_url), _err)
    else:
        if key == "-":
            key = getpass.getpass("Caudals API key: ") if sys.stdin.isatty() else sys.stdin.readline()
        key = key.strip()
        if not key:
            raise UsageError("No API key given.")
        org = (Client(api_key=key, base_url=args.base_url).me() or {}).get("organization") or {}
        organization = org.get("name") or org.get("slug") or "Caudals"
    data = read_config_file()
    data["api_key"] = key
    if args.base_url and args.base_url.rstrip("/") != DEFAULT_BASE_URL:
        data["base_url"] = args.base_url.rstrip("/")
    else:
        data.pop("base_url", None)
    path = write_config_file(data)
    _err("Connected to %s. The key is saved in %s" % (organization, path))
    if os.environ.get("CAUDALS_API_KEY", key) != key:
        _err("CAUDALS_API_KEY is set, and it wins over the saved key.")
    return EXIT_OK


def cmd_logout(args: argparse.Namespace) -> int:
    path = config_path()
    if delete_config_file():
        _err("Removed %s" % path)
    else:
        _err("Not logged in (%s does not exist)" % path)
    if os.environ.get("CAUDALS_API_KEY"):
        _err("CAUDALS_API_KEY is still set in this shell.")
    return EXIT_OK


def cmd_agents(args: argparse.Namespace) -> int:
    agents = _client(args).list_agents()
    if args.json:
        _json(agents)
        return EXIT_OK
    if not agents:
        _err("No agents yet. Send traces or create one in the app.")
        return EXIT_OK
    _table(
        [
            (a.get("slug"), a.get("name"), a.get("status"), _percent(a.get("pass_rate")), (a.get("last_evaluation_at") or "")[:10])
            for a in agents
        ],
        ("slug", "name", "status", "pass rate", "last evaluation"),
    )
    return EXIT_OK


def cmd_datasets_list(args: argparse.Namespace) -> int:
    datasets = _client(args).list_datasets(args.agent)
    if args.json:
        _json(datasets)
        return EXIT_OK
    if not datasets:
        _err("No datasets%s." % (" for %s" % args.agent if args.agent else ""))
        return EXIT_OK
    _table(
        [(d.get("id"), d.get("name"), d.get("latest_version"), d.get("case_count"), (d.get("updated_at") or "")[:10]) for d in datasets],
        ("id", "name", "version", "cases", "updated"),
    )
    return EXIT_OK


def cmd_datasets_pull(args: argparse.Namespace) -> int:
    client = _client(args)
    dataset = client.resolve_dataset(args.dataset, args.agent)
    version = args.version or "latest"
    cases = client.list_cases(dataset["id"], version)
    lines = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    label = "v%s" % (dataset.get("latest_version") if version == "latest" else version)
    if args.output and args.output != "-":
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(lines)
        _err("Wrote %d cases of %s %s to %s" % (len(cases), dataset.get("name") or dataset["id"], label, args.output))
    else:
        sys.stdout.write(lines)
        sys.stdout.flush()
    return EXIT_OK


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    try:
        handle = sys.stdin if path == "-" else open(path, "r", encoding="utf-8")
    except OSError as exc:
        raise UsageError("Cannot read %s: %s" % (path, exc.strerror or exc))
    cases = []
    with handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except ValueError as exc:
                raise UsageError("%s line %d is not valid JSON: %s" % (path, number, exc))
            if not isinstance(case, dict):
                raise UsageError("%s line %d is not a JSON object" % (path, number))
            if "input" not in case and "scenario" not in case:
                raise UsageError("%s line %d has neither input nor scenario" % (path, number))
            cases.append(case)
    if not cases:
        raise UsageError("%s holds no cases" % path)
    return cases


def cmd_datasets_push(args: argparse.Namespace) -> int:
    cases = read_jsonl(args.file)
    client = _client(args)
    try:
        dataset = client.resolve_dataset(args.dataset, args.agent)
    except CaudalsAPIError as exc:
        if exc.status != 404 or not args.create:
            if exc.status == 404 and not is_uuid(args.dataset):
                _err("Pass --create --agent <agent> to create dataset %r." % args.dataset)
            raise
        if not args.agent:
            raise UsageError("--create needs --agent")
        created = client.create_dataset(args.agent, args.dataset, description=args.message, cases=cases)
        _err("Created dataset %s (%s) with %d cases as version 1" % (args.dataset, created.get("id"), len(cases)))
        if args.json:
            _json(created)
        return EXIT_OK
    published = client.publish_dataset_version(dataset["id"], cases, args.message) or {}
    number = published.get("number") or published.get("version") or published.get("latest_version")
    _err(
        "Published %s %s with %d cases"
        % (dataset.get("name") or dataset["id"], "v%s" % number if number else "a new version", len(cases))
    )
    if args.json:
        _json(published)
    return EXIT_OK


class StillRunning(CaudalsError):
    """``--timeout`` passed before the evaluation ended: the CI gate fails (exit 1)."""


def wait_for(client: Client, evaluation_id: str, timeout: float, interval: float = 2.0, quiet: bool = False) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_status = None
    while True:
        evaluation = client.get_evaluation(evaluation_id)
        status = evaluation.get("status")
        if status != last_status and not quiet:
            _err("Status: %s" % status)
            last_status = status
        if status in TERMINAL:
            return evaluation
        if time.monotonic() >= deadline:
            raise StillRunning("Timed out after %ds; evaluation %s is still %s" % (timeout, evaluation_id, status))
        time.sleep(interval)
        interval = min(interval * 1.5, 10.0)


def _summary(evaluation: Dict[str, Any]) -> str:
    counts = evaluation.get("counts") or {}
    lines = [
        "Evaluation %s %s: pass rate %s (%s passed, %s partial, %s failed, %s errors of %s)"
        % (
            evaluation.get("id"),
            evaluation.get("status"),
            _percent(evaluation.get("pass_rate")),
            counts.get("passed", 0),
            counts.get("partial", 0),
            counts.get("failed", 0),
            counts.get("errors", 0),
            counts.get("total", 0),
        )
    ]
    by_risk = evaluation.get("by_risk") or {}
    if by_risk:
        lines.append("By risk: " + " · ".join("%s %s" % (k, _percent(v)) for k, v in by_risk.items()))
    if evaluation.get("url"):
        lines.append(evaluation["url"])
    return "\n".join(lines)


def verdict_exit(evaluation: Dict[str, Any], min_pass_rate: Optional[float]) -> int:
    if evaluation.get("status") != "completed":
        return EXIT_BELOW_BAR
    if min_pass_rate is not None:
        rate = evaluation.get("pass_rate")
        if rate is None or float(rate) < min_pass_rate:
            return EXIT_BELOW_BAR
    return EXIT_OK


def cmd_eval_run(args: argparse.Namespace) -> int:
    if args.min_pass_rate is not None and not 0 <= args.min_pass_rate <= 1:
        raise UsageError("--min-pass-rate is a number from 0 to 1, such as 0.8")
    client = _client(args)
    dataset_id = args.dataset if is_uuid(args.dataset) else client.resolve_dataset(args.dataset, args.agent)["id"]
    evaluation = client.create_evaluation(
        agent=args.agent,
        dataset=dataset_id,
        dataset_version=args.dataset_version,
        agent_version=args.agent_version,
        metrics=args.metric or None,
        name=args.name,
        mode="remote",
    )
    _err("Started evaluation %s (%s)" % (evaluation.get("id"), evaluation.get("status")))
    if evaluation.get("url"):
        _err(evaluation["url"])
    if not (args.wait or args.min_pass_rate is not None):
        if args.json:
            _json(evaluation)
        else:
            _out(evaluation.get("id") or "")
        return EXIT_OK
    final = wait_for(client, evaluation["id"], args.timeout, interval=args.poll_interval, quiet=args.json)
    code = verdict_exit(final, args.min_pass_rate)
    if args.json:
        _json(final)
    else:
        _out(_summary(final))
        if args.min_pass_rate is not None and final.get("status") == "completed":
            _out("Bar %s: %s" % (_percent(args.min_pass_rate), "passed" if code == EXIT_OK else "NOT MET"))
    return code


def _trace_line(trace: Dict[str, Any]) -> str:
    started = (trace.get("started_at") or "")[:19].replace("T", " ")
    status = trace.get("status") or "ok"
    latency = trace.get("latency_ms")
    latency_text = "%dms" % latency if isinstance(latency, (int, float)) else ""
    name = trace.get("name") or ""
    env = trace.get("environment") or ""
    return "  ".join(
        part
        for part in (
            started,
            ("ERROR" if status == "error" else "ok").ljust(5),
            env.ljust(11),
            latency_text.rjust(7),
            trace.get("id") or "",
            name,
            _short(trace.get("input"), 50),
        )
        if part is not None
    ).rstrip()


def cmd_traces_tail(args: argparse.Namespace) -> int:
    client = _client(args)
    seen: List[str] = []
    seen_set = set()

    def show(traces: Iterable[Dict[str, Any]]) -> Optional[str]:
        newest = None
        for trace in traces:
            trace_id = trace.get("id")
            if trace_id in seen_set:
                continue
            seen.append(trace_id)
            seen_set.add(trace_id)
            if len(seen) > 5000:
                seen_set.discard(seen.pop(0))
            _out(json.dumps(trace, ensure_ascii=False) if args.json else _trace_line(trace))
            newest = trace.get("started_at") or newest
        return newest

    since = args.since
    if not since:
        page = client.list_traces(agent=args.agent, environment=args.environment, order="desc", limit=args.last) or {}
        recent = list(reversed(page.get("data") or []))
        since = show(recent) or _now_iso()
    _err("Following traces of %s (Ctrl-C to stop)" % args.agent)
    polls = 0
    try:
        while args.max_polls is None or polls < args.max_polls:
            polls += 1
            page = client.list_traces(agent=args.agent, environment=args.environment, since=since, order="asc", limit=200) or {}
            since = show(page.get("data") or []) or since
            if args.max_polls is not None and polls >= args.max_polls:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    return EXIT_OK


def _now_iso() -> str:
    from ._serialize import iso, now

    return iso(now())


def cmd_results(args: argparse.Namespace) -> int:
    client = _client(args)
    evaluation = client.get_evaluation(args.evaluation_id)
    rows = client.list_results(args.evaluation_id)
    if args.failed:
        rows = [r for r in rows if r.get("verdict") != "pass"]
    if args.json:
        _json({"evaluation": evaluation, "results": rows})
        return EXIT_OK
    _out(_summary(evaluation))
    _out()
    if not rows:
        _out("No results%s." % (" outside pass" if args.failed else ""))
        return EXIT_OK
    table = []
    for row in rows:
        failed = [s for s in row.get("scores") or [] if s.get("passed") is False]
        detail = "; ".join("%s: %s" % (s.get("metric"), _short(s.get("reason") or "failed", 70)) for s in failed)
        if not detail and row.get("verdict") == "error":
            detail = _short((row.get("error") or {}).get("message") or "error", 70)
        table.append((row.get("case_key") or row.get("case_id"), row.get("verdict"), detail))
    _table(table, ("case", "verdict", "failed metrics"))
    return EXIT_OK


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _rate(value: str) -> float:
    try:
        rate = float(value.rstrip("%")) / (100 if value.endswith("%") else 1)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a number from 0 to 1, such as 0.8")
    if not 0 <= rate <= 1:
        raise argparse.ArgumentTypeError("expected a number from 0 to 1, such as 0.8")
    return rate


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--api-key", default=argparse.SUPPRESS, help="API key (default: CAUDALS_API_KEY or the saved login)")
    common.add_argument("--base-url", default=argparse.SUPPRESS, help="API base URL (default: %s)" % DEFAULT_BASE_URL)

    parser = argparse.ArgumentParser(
        prog="caudals",
        description="Caudals: trace, evaluate and monitor AI agents.",
        epilog="Exit codes: 0 ok, 1 evaluation under the bar, failed, cancelled or still running at --timeout, 2 usage error, 3 API or network error.",
    )
    parser.add_argument("--version", action="version", version="caudals %s (python)" % __version__)
    parser.add_argument("--api-key", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--base-url", default=None, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    login = commands.add_parser("login", parents=[common], help="approve this computer in the browser and save its key")
    login.set_defaults(func=cmd_login)

    logout = commands.add_parser("logout", parents=[common], help="remove the saved API key")
    logout.set_defaults(func=cmd_logout)

    agents = commands.add_parser("agents", parents=[common], help="list the organization's agents")
    agents.add_argument("--json", action="store_true", help="print JSON")
    agents.set_defaults(func=cmd_agents)

    datasets = commands.add_parser("datasets", help="list, pull and push datasets")
    dataset_commands = datasets.add_subparsers(dest="datasets_command", metavar="<command>")
    ds_list = dataset_commands.add_parser("list", parents=[common], help="list datasets")
    ds_list.add_argument("--agent", help="only this agent's datasets")
    ds_list.add_argument("--json", action="store_true", help="print JSON")
    ds_list.set_defaults(func=cmd_datasets_list)
    pull = dataset_commands.add_parser("pull", parents=[common], help="write a dataset version as JSON Lines")
    pull.add_argument("dataset", help="dataset id, or name with --agent")
    pull.add_argument("--agent", help="agent slug or id, to find the dataset by name")
    pull.add_argument("--version", help="version number (default: latest)")
    pull.add_argument("-o", "--output", help="file to write (default: stdout)")
    pull.set_defaults(func=cmd_datasets_pull)
    push = dataset_commands.add_parser("push", parents=[common], help="publish a JSON Lines file as the next version")
    push.add_argument("dataset", help="dataset id, or name with --agent")
    push.add_argument("file", help="JSON Lines file, one case per line (- for stdin)")
    push.add_argument("-m", "--message", required=True, help="what changed in this version")
    push.add_argument("--agent", help="agent slug or id, to find or create the dataset by name")
    push.add_argument("--create", action="store_true", help="create the dataset when it does not exist")
    push.add_argument("--json", action="store_true", help="print the API answer as JSON")
    push.set_defaults(func=cmd_datasets_push)
    datasets.set_defaults(func=None, help_parser=datasets)

    evals = commands.add_parser("eval", help="run evaluations")
    eval_commands = evals.add_subparsers(dest="eval_command", metavar="<command>")
    run = eval_commands.add_parser(
        "run",
        parents=[common],
        help="start a remote evaluation, where Caudals calls the agent through its connection",
    )
    run.add_argument("--agent", required=True, help="agent slug or id")
    run.add_argument("--dataset", required=True, help="dataset id or name")
    run.add_argument("--dataset-version", help="dataset version (default: latest)")
    run.add_argument("--agent-version", help="agent version to record")
    run.add_argument("--metric", action="append", help="metric key; repeat for several (default: the dataset's)")
    run.add_argument("--name", help="evaluation name")
    run.add_argument("--wait", action="store_true", help="wait until it is scored")
    run.add_argument("--min-pass-rate", type=_rate, help="exit 1 under this pass rate (0-1); implies --wait")
    run.add_argument("--timeout", type=float, default=3600.0, help="seconds to wait (default: 3600)")
    run.add_argument("--poll-interval", type=float, default=2.0, help=argparse.SUPPRESS)
    run.add_argument("--json", action="store_true", help="print the evaluation as JSON")
    run.set_defaults(func=cmd_eval_run)
    evals.set_defaults(func=None, help_parser=evals)

    traces = commands.add_parser("traces", help="follow production traces")
    trace_commands = traces.add_subparsers(dest="traces_command", metavar="<command>")
    tail = trace_commands.add_parser("tail", parents=[common], help="print new traces as they arrive")
    tail.add_argument("--agent", required=True, help="agent slug or id")
    tail.add_argument("--environment", help="production, staging or development")
    tail.add_argument("--since", help="start after this ISO 8601 time instead of the last few traces")
    tail.add_argument("--last", type=int, default=10, help="recent traces to show first (default: 10)")
    tail.add_argument("--interval", type=float, default=2.0, help="seconds between polls (default: 2)")
    tail.add_argument("--json", action="store_true", help="print one JSON object per line")
    tail.add_argument("--max-polls", type=int, default=None, help=argparse.SUPPRESS)
    tail.set_defaults(func=cmd_traces_tail)
    traces.set_defaults(func=None, help_parser=traces)

    results = commands.add_parser("results", parents=[common], help="show an evaluation's verdicts")
    results.add_argument("evaluation_id", help="evaluation id")
    results.add_argument("--failed", action="store_true", help="only cases that did not pass")
    results.add_argument("--json", action="store_true", help="print JSON")
    results.set_defaults(func=cmd_results)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse: --help, --version or a usage error
        return int(exc.code or 0) if isinstance(exc.code, int) else EXIT_USAGE
    func = getattr(args, "func", None)
    if func is None:
        (getattr(args, "help_parser", None) or parser).print_help(sys.stderr)
        return EXIT_USAGE
    try:
        return int(func(args) or 0)
    except UsageError as exc:
        _err("caudals: %s" % exc)
        return EXIT_USAGE
    except StillRunning as exc:
        _err("Error: %s" % exc)
        return EXIT_BELOW_BAR
    except CaudalsAPIError as exc:
        _err("caudals: %s" % exc)
        if exc.status == 401:
            _err("Run `caudals login` or set CAUDALS_API_KEY.")
        for detail in exc.details[:10]:
            _err("  %s" % (json.dumps(detail, ensure_ascii=False) if not isinstance(detail, str) else detail))
        return EXIT_API
    except CaudalsConnectionError as exc:
        _err("caudals: %s" % exc)
        return EXIT_API
    except CaudalsError as exc:
        _err("caudals: %s" % exc)
        return EXIT_API
    except KeyboardInterrupt:
        _err("Interrupted")
        return 130
    except BrokenPipeError:
        return EXIT_OK


def run() -> None:
    sys.exit(main())


if __name__ == "__main__":
    run()
