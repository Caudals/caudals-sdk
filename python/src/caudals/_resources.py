"""``caudals <thing> list``, ``caudals issues``, ``caudals release``, and
``caudals api``, which reaches everything else of the API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from ._client import CaudalsAPIError, Client, _seg, is_uuid
from ._output import UsageError, err, out, percent, print_json, short, table

Row = Callable[[Dict[str, Any]], Sequence[Any]]


class Listing(NamedTuple):
    help: str
    path: str  # with {agent} when --agent is required
    headers: Tuple[str, ...]
    row: Row


def _day(value: Any) -> str:
    return (value or "")[:10]


def _agent(thing: Dict[str, Any]) -> str:
    return (thing.get("agent") or {}).get("slug") or ""


def _alert_state(alert: Dict[str, Any]) -> str:
    return "firing" if alert.get("firing") else "on" if alert.get("enabled") else "off"


LISTINGS: Dict[str, Listing] = {
    "evaluations": Listing(
        "list evaluations",
        "/evaluations",
        ("id", "name", "status", "pass rate", "started"),
        lambda e: (e.get("id"), short(e.get("name"), 50), e.get("status"), percent(e.get("pass_rate")), _day(e.get("created_at"))),
    ),
    "issues": Listing(
        "list, read, close and reopen issues",
        "/issues",
        ("number", "agent", "severity", "times", "title"),
        lambda i: (i.get("number"), _agent(i), i.get("severity"), i.get("times"), short(i.get("title"), 80)),
    ),
    "versions": Listing(
        "list the versions of an agent",
        "/agents/{agent}/versions",
        ("version", "labels", "saved", "message"),
        lambda v: (v.get("number"), ", ".join(v.get("labels") or []), _day(v.get("created_at")), short(v.get("message"), 60)),
    ),
    "rules": Listing(
        "list the rules of an agent",
        "/agents/{agent}/rules",
        ("rule", "risk", "critical", "title"),
        lambda r: (r.get("key"), r.get("risk"), "yes" if r.get("critical") else "", short(r.get("title"), 80)),
    ),
    "documents": Listing(
        "list the documents your agents answer from",
        "/documents",
        ("id", "name", "status", "updated"),
        lambda d: (d.get("id"), short(d.get("name"), 60), d.get("status"), _day(d.get("updated_at"))),
    ),
    "metrics": Listing(
        "list metrics",
        "/metrics",
        ("key", "name", "judged by", "risk", "from"),
        lambda m: (m.get("key"), short(m.get("name"), 50), m.get("type"), m.get("risk"), "you" if m.get("own") else "Caudals"),
    ),
    "topics": Listing(
        "list what people ask an agent about",
        "/agents/{agent}/topics",
        ("topic", "conversations", "before", "theme"),
        lambda t: (short(t.get("name"), 50), t.get("conversations"), t.get("before"), t.get("theme")),
    ),
    "users": Listing(
        "list the people who write to an agent",
        "/agents/{agent}/users",
        ("user", "conversations", "mood", "last"),
        lambda u: (u.get("id"), u.get("conversations"), u.get("mood"), _day(u.get("last_at"))),
    ),
    "questions": Listing(
        "list the questions asked of the conversations",
        "/agents/{agent}/questions",
        ("number", "status", "yes", "no", "unclear", "question"),
        lambda q: (q.get("number"), q.get("status"), q.get("yes"), q.get("no"), q.get("unclear"), short(q.get("ask"), 80)),
    ),
    "alerts": Listing(
        "list the alerts of an agent",
        "/agents/{agent}/alerts",
        ("id", "state", "name", "when"),
        lambda a: (a.get("id"), _alert_state(a), short(a.get("name"), 50), short(a.get("says"), 80)),
    ),
    "automations": Listing(
        "list the automations of an agent",
        "/agents/{agent}/automations",
        ("number", "state", "name"),
        lambda a: (a.get("number"), "on" if a.get("enabled") else "off", short(a.get("name"), 80)),
    ),
    "dashboards": Listing(
        "list dashboards",
        "/dashboards",
        ("number", "name", "agent", "address"),
        lambda d: (d.get("number"), short(d.get("name"), 50), _agent(d) or "all", d.get("url")),
    ),
}


def _client(args: argparse.Namespace) -> Client:
    return Client(api_key=getattr(args, "api_key", None), base_url=getattr(args, "base_url", None))


def cmd_list(args: argparse.Namespace) -> int:
    listing = LISTINGS[args.command]
    params: Dict[str, Any] = {}
    if "{agent}" in listing.path:
        path = listing.path.format(agent=_seg(args.agent))
    else:
        path = listing.path
        params["agent"] = args.agent
    if args.command == "issues":
        params["status"] = args.status
    rows = list(_client(args).paginate(path, params))
    if args.json:
        print_json(rows)
    elif rows:
        table([listing.row(r) for r in rows], listing.headers)
    else:
        err("No %s." % args.command)
    return 0


def _find_issue(client: Client, ref: str, agent: Optional[str]) -> Dict[str, Any]:
    """By its id, or by the number it has in its agent."""
    if is_uuid(ref):
        return client.request("GET", "/issues/" + ref)
    number = ref.lstrip("#")
    if not number.isdigit():
        raise UsageError("An issue is its id, or its number with --agent")
    if not agent:
        raise UsageError("Say the agent too: --agent. Numbers repeat from one agent to another")
    found = (client.request("GET", "/issues", params={"agent": agent, "number": number}) or {}).get("data") or []
    if not found:
        raise CaudalsAPIError(404, "not_found", "Issue %s not found" % number)
    return client.request("GET", "/issues/" + found[0]["id"])


def cmd_issue_get(args: argparse.Namespace) -> int:
    issue = _find_issue(_client(args), args.issue, args.agent)
    if args.json:
        print_json(issue)
        return 0
    out("%s #%s: %s" % (_agent(issue), issue.get("number"), issue.get("title")))
    times = "once" if issue.get("times") == 1 else "%s times" % issue.get("times")
    out("%s, %s, seen %s, last on %s" % (issue.get("status"), issue.get("severity"), times, _day(issue.get("last_seen_at"))))
    for name, key in (("", "description"), ("Cause: ", "cause"), ("Suggested fix: ", "suggested_fix")):
        if issue.get(key):
            out("\n" + name + issue[key])
    if issue.get("url"):
        out("\n" + issue["url"])
    return 0


def cmd_issue_status(args: argparse.Namespace) -> int:
    client = _client(args)
    issue = client.request("PATCH", "/issues/" + _find_issue(client, args.issue, args.agent)["id"], json_body={"status": args.to})
    if args.json:
        print_json(issue)
    else:
        err("%s: %s" % ("Closed" if args.to == "resolved" else "Open again", issue.get("title")))
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    client = _client(args)
    agent = "/agents/" + _seg(args.agent)
    release = client.request("GET", "%s/versions/%s/release" % (agent, _seg(args.version))) or {}
    version, ready = release.get("version"), bool(release.get("ready"))
    if ready and not args.check:
        client.request("PUT", agent + "/labels/production", json_body={"version": version})
    if args.json:
        print_json(dict(release, released=ready and not args.check))
        return 0 if ready else 1
    for condition in release.get("conditions") or []:
        out("%s  %s: %s" % (str(condition.get("state")).ljust(7), condition.get("name"), condition.get("says")))
    out("Version %s %s" % (version, "cannot go live yet" if not ready else "can go live" if args.check else "is live"))
    return 0 if ready else 1


METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".html": "text/html",
    ".htm": "text/html",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".txt": "text/plain",
}


def _read(path: str) -> bytes:
    try:
        if path == "-":
            stream = getattr(sys.stdin, "buffer", None)
            return stream.read() if stream else sys.stdin.read().encode("utf-8")
        with open(path, "rb") as handle:
            return handle.read()
    except OSError as exc:
        raise UsageError("Cannot read %s: %s" % (path, exc.strerror or exc))


def _data(value: str) -> Any:
    """The JSON itself, ``@file``, or ``-`` for the standard input."""
    try:
        text = _read(value[1:] if value.startswith("@") else "-").decode("utf-8-sig") if value == "-" or value.startswith("@") else value
        return json.loads(text)
    except ValueError as exc:
        raise UsageError("--data is not valid JSON: %s" % exc)


def cmd_api(args: argparse.Namespace) -> int:
    method = args.method.upper()
    if method not in METHODS:
        raise UsageError("%s is not a method; use %s" % (args.method, ", ".join(METHODS)))
    path = "/" + args.path.lstrip("/")
    if path == "/v1" or path.startswith("/v1/"):
        path = path[3:]
    pairs: List[Tuple[str, str]] = []
    for pair in args.query or []:
        name, sign, value = pair.partition("=")
        if not sign or not name:
            raise UsageError("--query is name=value, such as --query status=open")
        pairs.append((name, value))
    if pairs:
        path += ("&" if "?" in path else "?") + urllib.parse.urlencode(pairs)
    if args.data is not None and args.file:
        raise UsageError("Send --data or --file, one of the two")
    if method == "GET" and (args.data is not None or args.file):
        raise UsageError("GET sends nothing; use --query")
    if args.all and method != "GET":
        raise UsageError("--all is for GET")
    client = _client(args)
    if args.all:
        print_json({"data": list(client.paginate(path)), "next_cursor": None})
        return 0
    if args.file:
        kind = TYPES.get(os.path.splitext(args.file)[1].lower(), "application/octet-stream")
        answer = client.request(method, path, content=_read(args.file), content_type=kind)
    else:
        answer = client.request(method, path, json_body=None if args.data is None else _data(args.data))
    if answer is not None:
        print_json(answer)
    return 0


def add_resources(commands: Any, common: argparse.ArgumentParser) -> None:
    asks_agent = "agent slug or id"
    for name, listing in LISTINGS.items():
        parser = commands.add_parser(name, help=listing.help)
        actions = parser.add_subparsers(dest="action", metavar="<command>")
        parser.set_defaults(func=None, help_parser=parser)
        lists = actions.add_parser("list", parents=[common], help="list them")
        needed = "{agent}" in listing.path
        lists.add_argument("--agent", required=needed, help=asks_agent if needed else "only this agent's")
        if name == "issues":
            state = lists.add_mutually_exclusive_group()
            state.add_argument("--status", choices=("open", "resolved", "ignored"), default="open", help="default: open")
            state.add_argument("--open", dest="status", action="store_const", const="open", help="the same as --status open")
        lists.add_argument("--json", action="store_true", help="print JSON")
        lists.set_defaults(func=cmd_list)
        if name != "issues":
            continue
        for action, to, says in (("get", None, "read an issue"), ("close", "resolved", "close an issue"), ("reopen", "open", "open an issue again")):
            one = actions.add_parser(action, parents=[common], help=says)
            one.add_argument("issue", help="issue id, or its number with --agent")
            one.add_argument("--agent", help=asks_agent)
            one.add_argument("--json", action="store_true", help="print JSON")
            one.set_defaults(func=cmd_issue_status if to else cmd_issue_get, to=to)

    release = commands.add_parser("release", parents=[common], help="put a version of an agent live, if it meets its conditions")
    release.add_argument("--agent", required=True, help=asks_agent)
    release.add_argument("--version", required=True, help="version number, a label, or latest")
    release.add_argument("--check", action="store_true", help="only say whether it can go live; exit 1 when it cannot")
    release.add_argument("--json", action="store_true", help="print JSON")
    release.set_defaults(func=cmd_release)

    api = commands.add_parser("api", parents=[common], help="call any endpoint of the API and print its answer")
    api.add_argument("method", help=", ".join(METHODS))
    api.add_argument("path", help="such as /agents/patient-agent/topics")
    api.add_argument("-d", "--data", help="JSON to send, @file, or - for the standard input")
    api.add_argument("-q", "--query", action="append", metavar="NAME=VALUE", help="repeat for several")
    api.add_argument("--file", help="file to send as it is, such as a document")
    api.add_argument("--all", action="store_true", help="follow every page of a list")
    api.set_defaults(func=cmd_api)
