"""A small Caudals API for the tests, built from the public
API reference (https://docs.caudals.com/api) and testdata/fixtures.json. The TypeScript suite has the same
server in test/mock-api.ts: change both.

The suites of the other languages run this file (``python3 mock_api.py``). It prints its address, and they drive it
over HTTP: ``POST /_mock/reset``, ``POST /_mock/fail``, ``GET /_mock/requests`` and ``GET /_mock/events``."""

from __future__ import annotations

import copy
import gzip
import json
import sys
import threading
import time
import urllib.parse
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# testdata/ beside python/ in the repository, inside the package in the sdist
_HERE = Path(__file__).resolve()
TESTDATA = next((p for p in (_HERE.parents[2] / "testdata", _HERE.parents[1] / "testdata") if p.is_dir()), _HERE.parents[2] / "testdata")
FIXTURES = TESTDATA / "fixtures.json"
VALID_KEY = "caudals_sk_test_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5"

CODES = {
    400: "invalid_request",
    401: "unauthenticated",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "payload_too_large",
    429: "rate_limited",
    500: "internal",
    502: "internal",
    503: "unavailable",
}
REQUIRED = {
    "session": ("id", "agent"),
    "trace": ("id", "agent", "started_at"),
    "span": ("id", "trace_id", "kind", "name", "started_at"),
    "feedback": ("id", "trace_id"),
    "agent_config": ("agent", "fingerprint"),
}
SPAN_KINDS = {"llm", "tool", "retrieval", "agent", "handoff", "guardrail", "embedding", "rerank", "chain", "function", "event"}
MAX_EVENTS = 1000
MAX_BYTES = 5 * 1024 * 1024


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (datetime.now(timezone.utc).microsecond // 1000)


class Recorded:
    def __init__(self, method: str, path: str, query: Dict[str, str], headers: Dict[str, str], raw: bytes, body: Any, gzipped: bool) -> None:
        self.method = method
        self.path = path
        self.query = query
        self.headers = headers
        self.raw = raw
        self.body = body
        self.gzipped = gzipped

    def __repr__(self) -> str:
        return "<%s %s>" % (self.method, self.path)


class ApiError(Exception):
    def __init__(self, status: int, message: str = "", details: Optional[list] = None, headers: Optional[Dict[str, str]] = None) -> None:
        self.status = status
        self.message = message or CODES.get(status, "error")
        self.details = details or []
        self.headers = headers or {}


class MockAPI:
    def __init__(self) -> None:
        self.fixtures = json.loads(FIXTURES.read_text(encoding="utf-8"))
        self.key_prefix: str = self.fixtures["valid_key_prefix"]
        self.page_size_cap: int = self.fixtures["page_size_cap"]
        self.lock = threading.RLock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_class())
        self.server.daemon_threads = True
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        self._thread: Optional[threading.Thread] = None
        self.reset()

    def reset(self) -> None:
        self.requests: List[Recorded] = []
        self.failures: Dict[str, List[Tuple[int, Optional[str]]]] = defaultdict(list)
        self.events: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.event_order: List[Tuple[str, str]] = []
        self.idempotent: Dict[Tuple[str, str, str], Tuple[int, Any]] = {}
        self.agents = copy.deepcopy(self.fixtures["agents"])
        self.datasets = copy.deepcopy(self.fixtures["datasets"])
        self.cases: Dict[str, Dict[str, List[dict]]] = copy.deepcopy(self.fixtures["dataset_cases"])
        self.versions: Dict[str, List[dict]] = defaultdict(list)
        self.evaluations: Dict[str, Dict[str, Any]] = {e["id"]: copy.deepcopy(e) for e in self.fixtures["evaluations"]}
        self.results: Dict[str, Dict[str, dict]] = {
            eid: {r["case_id"]: copy.deepcopy(r) for r in rows} for eid, rows in self.fixtures["evaluation_results"].items()
        }
        self.reads: Dict[str, int] = defaultdict(int)
        self.otlp: List[Recorded] = []
        self._counter = 0
        # What the browser approval answers each time the command line asks. The last one repeats.
        self.approvals: List[str] = []
        # What people ask in the playground, and what the programs said, by the id of the call.
        self.questions: List[Dict[str, Any]] = []
        self.said: Dict[str, Dict[str, Any]] = {}

    # -- test helpers -------------------------------------------------------

    def start(self) -> "MockAPI":
        self._thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def fail(self, path: str, status: int, times: int = 1, retry_after: Optional[str] = None) -> None:
        """Answer the next ``times`` requests to ``path`` (a prefix when it
        ends with ``*``) with ``status``."""
        with self.lock:
            self.failures[path].extend([(status, retry_after)] * times)

    def calls(self, path: Optional[str] = None, method: Optional[str] = None) -> List[Recorded]:
        with self.lock:
            return [r for r in self.requests if (path is None or r.path == path) and (method is None or r.method == method)]

    def ingested(self, type_: Optional[str] = None) -> List[Dict[str, Any]]:
        """Merged events in arrival order."""
        with self.lock:
            return [copy.deepcopy(self.events[k]) for k in self.event_order if type_ is None or k[0] == type_]

    def ingest_batches(self) -> List[List[Dict[str, Any]]]:
        return [r.body["events"] for r in self.calls("/v1/ingest", "POST") if isinstance(r.body, dict) and "events" in r.body]

    # -- HTTP plumbing ------------------------------------------------------

    def _handler_class(self) -> type:
        api = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # silence
                pass

            def _serve(self) -> None:
                api._dispatch(self)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _serve

        return Handler

    def _respond(self, handler: BaseHTTPRequestHandler, status: int, payload: Any, headers: Optional[Dict[str, str]] = None) -> None:
        body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        with self.lock:
            self._counter += 1
            request_id = "req_%06d" % self._counter
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("x-request-id", request_id)
        for key, value in (headers or {}).items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.wfile.write(body)

    def _error(self, handler: BaseHTTPRequestHandler, err: ApiError) -> None:
        self._respond(
            handler,
            err.status,
            {"error": {"code": CODES.get(err.status, "error"), "message": err.message, "details": err.details}},
            err.headers,
        )

    def _dispatch(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urllib.parse.urlsplit(handler.path)
        path = parsed.path
        query = {k: v[-1] for k, v in urllib.parse.parse_qs(parsed.query).items()}
        headers = {k.lower(): v for k, v in handler.headers.items()}
        length = int(headers.get("content-length") or 0)
        raw = handler.rfile.read(length) if length else b""
        gzipped = headers.get("content-encoding") == "gzip"
        body: Any = None
        decode_error = None
        try:
            data = gzip.decompress(raw) if gzipped else raw
            if data:
                if len(data) > MAX_BYTES:
                    decode_error = ApiError(413, "The body is larger than 5 MB")
                body = json.loads(data.decode("utf-8")) if "json" in headers.get("content-type", "json") else data
        except Exception as exc:
            decode_error = ApiError(400, "Invalid body: %s" % exc)
        if path.startswith("/_mock/"):
            self._respond(handler, 200, self._control(path[len("/_mock/") :], body))
            return
        record = Recorded(handler.command, path, query, headers, raw, body, gzipped)
        with self.lock:
            self.requests.append(record)
            queued = self.failures.get(path)
            if not queued:  # a key ending in * matches a path prefix
                queued = next((q for k, q in self.failures.items() if k.endswith("*") and q and path.startswith(k[:-1])), None)
            failure = queued.pop(0) if queued else None
        try:
            if failure is not None:
                status, retry_after = failure
                raise ApiError(status, "Injected failure", headers={"Retry-After": retry_after} if retry_after else None)
            if not path.startswith("/v1/login"):  # signing in through the browser needs no key
                self._authenticate(path, headers)
            if decode_error:
                raise decode_error
            key = headers.get("idempotency-key")
            if handler.command != "GET" and key:
                with self.lock:
                    cached = self.idempotent.get((handler.command, path, key))
                if cached is not None:
                    self._respond(handler, cached[0], cached[1])
                    return
            status, payload = self._route(handler.command, path, query, body, record)
            if handler.command != "GET" and key:
                with self.lock:
                    self.idempotent[(handler.command, path, key)] = (status, payload)
            self._respond(handler, status, payload)
        except ApiError as err:
            self._error(handler, err)
        except Exception as exc:  # a bug in the mock: answer 500 and keep going
            self._error(handler, ApiError(500, "mock error: %r" % exc))

    def _control(self, action: str, body: Any) -> Any:
        """What the suites written in other languages ask of the mock."""
        if action == "reset":
            self.reset()
        elif action == "fail":
            self.fail(body["path"], body["status"], body.get("times", 1), body.get("retry_after"))
        elif action == "events":
            return self.ingested()
        elif action == "requests":
            return [{"method": r.method, "path": r.path, "query": r.query, "headers": r.headers, "body": r.body, "gzipped": r.gzipped} for r in self.calls()]
        return {}

    def _authenticate(self, path: str, headers: Dict[str, str]) -> None:
        auth = headers.get("authorization", "")
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not key and path.startswith("/otlp/"):
            key = headers.get("x-caudals-api-key", "")
        if not key.startswith(self.key_prefix):
            raise ApiError(401, "The API key is missing or invalid.")

    # -- routes -------------------------------------------------------------

    def _route(self, method: str, path: str, query: Dict[str, str], body: Any, record: Recorded) -> Tuple[int, Any]:
        parts = [urllib.parse.unquote(p) for p in path.strip("/").split("/")]
        if parts[:3] == ["otlp", "v1", "traces"] and method == "POST":
            with self.lock:
                self.otlp.append(record)
            return 200, {}
        if not parts or parts[0] != "v1":
            raise ApiError(404, "No route for %s" % path)
        parts = parts[1:]
        if parts == ["login"] and method == "POST":
            code = "HLVT-%d" % (2945 + len(self.calls("/v1/login")))
            return 201, {
                "device_code": "device-" + code,
                "user_code": code,
                "verification_url": "https://app.caudals.com/approve/" + code,
                "expires_in": 600,
                "interval": 3,
            }
        if parts == ["login", "token"] and method == "POST":
            with self.lock:
                status = (self.approvals.pop(0) if len(self.approvals) > 1 else self.approvals[0]) if self.approvals else "pending"
            if status != "approved":
                return 200, {"status": status}
            return 200, {"status": status, "api_key": VALID_KEY, "organization": self.fixtures["me"]["organization"]}
        answers = self.fixtures["answers"]
        if "%s %s" % (method, path) in answers:
            answer = answers["%s %s" % (method, path)]
            return (204, None) if answer is None else (200, answer)
        if method == "GET" and path in self.fixtures["lists"]:
            return 200, self._page(self.fixtures["lists"][path], query)
        head = parts[0] if parts else ""
        if head == "ingest" and method == "POST":
            return self._ingest(body)
        if head == "me" and method == "GET":
            return 200, self.fixtures["me"]
        if head == "agents":
            return self._agents(method, parts[1:], query, body)
        if head == "datasets":
            return self._datasets(method, parts[1:], query, body)
        if head == "evaluations":
            return self._evaluations(method, parts[1:], query, body)
        if head == "traces" and method == "GET":
            return self._traces(parts[1:], query)
        if head == "metrics" and method == "GET":
            return 200, self._page(self.fixtures["metrics"], query)
        if head == "programs" and method == "POST":
            return self._programs(parts[1:], body)
        raise ApiError(404, "No route for %s %s" % (method, path))

    def _page(self, items: List[Any], query: Dict[str, str]) -> Dict[str, Any]:
        try:
            limit = int(query.get("limit", 50))
        except ValueError:
            raise ApiError(400, "limit must be a number")
        if not 1 <= limit <= 200:
            raise ApiError(400, "limit must be 1 to 200")
        limit = min(limit, self.page_size_cap)
        start = int(query.get("cursor") or 0)
        chunk = items[start : start + limit]
        following = start + limit
        return {"data": copy.deepcopy(chunk), "next_cursor": str(following) if following < len(items) else None}

    # programs, run from the playground

    def _programs(self, parts: List[str], body: Dict[str, Any]) -> Tuple[int, Any]:
        if not parts:
            agent = next((a for a in self.agents if body["agent"] in (a["id"], a["slug"])), None)
            if agent is None:
                raise ApiError(404, "Agent not found")
            made = [{"id": "program-" + p["name"], "name": p["name"]} for p in body["programs"]]
            return 200, {"agent": {k: agent[k] for k in ("id", "slug", "name")}, "url": "https://app.caudals.com/playgrounds?agent=" + agent["slug"], "programs": made}
        if parts == ["next"]:
            with self.lock:
                calls, self.questions = self.questions[: body["most"]], self.questions[body["most"] :]
            if not calls:
                time.sleep(0.02)
            return 200, {"calls": calls}
        if parts[0] == "calls":
            with self.lock:
                self.said[parts[1]] = body
            return 204, None
        return 204, None  # stop

    # ingest

    def _ingest(self, body: Any) -> Tuple[int, Any]:
        if not isinstance(body, dict) or not isinstance(body.get("events"), list) or not isinstance(body.get("sdk"), dict):
            raise ApiError(400, "The envelope needs sdk and events")
        events = body["events"]
        if len(events) > MAX_EVENTS:
            raise ApiError(413, "At most 1000 events a request")
        rejected = []
        accepted = 0
        for index, event in enumerate(events):
            problem = self._check(event)
            if problem:
                rejected.append({"index": index, "code": "invalid_event", "message": problem})
                continue
            accepted += 1
            self._merge(event)
        return 202, {"accepted": accepted, "rejected": rejected}

    def _check(self, event: Any) -> Optional[str]:
        if not isinstance(event, dict):
            return "an event is an object"
        kind = event.get("type")
        if kind not in REQUIRED:
            return "type %r is unknown" % (kind,)
        for field in REQUIRED[kind]:
            if event.get(field) in (None, ""):
                return "%s.%s is required" % (kind, field)
        if kind == "span" and event["kind"] not in SPAN_KINDS:
            return "span.kind %r is unknown" % event["kind"]
        if kind == "session" and len(str(event["id"])) > 128:
            return "session.id is longer than 128 characters"
        return None

    def _merge(self, event: Dict[str, Any]) -> None:
        kind = event["type"]
        ident = "%s:%s" % (event["agent"], event["fingerprint"]) if kind == "agent_config" else str(event["id"])
        key = (kind, ident)
        with self.lock:
            stored = self.events.get(key)
            if stored is None:
                self.events[key] = copy.deepcopy(event)
                self.event_order.append(key)
            else:
                stored.update({k: copy.deepcopy(v) for k, v in event.items() if v is not None})

    # agents

    def _agent(self, ref: str) -> Dict[str, Any]:
        for agent in self.agents:
            if ref in (agent["id"], agent["slug"]):
                return agent
        raise ApiError(404, "No agent %s" % ref)

    def _agents(self, method: str, rest: List[str], query: Dict[str, str], body: Any) -> Tuple[int, Any]:
        if not rest:
            if method == "GET":
                return 200, self._page(self.agents, query)
            if method == "POST":
                if not isinstance(body, dict) or not body.get("name"):
                    raise ApiError(400, "name is required")
                agent = {
                    "id": str(uuid.uuid4()),
                    "slug": body.get("slug") or body["name"].lower().replace(" ", "-"),
                    "name": body["name"],
                    "description": body.get("description"),
                    "channel": body.get("channel"),
                    "status": "setup",
                    "production_version": None,
                    "pass_rate": None,
                    "last_evaluation_at": None,
                    "created_at": now_iso(),
                }
                with self.lock:
                    self.agents.append(agent)
                return 201, agent
        agent = self._agent(rest[0])
        if len(rest) == 1 and method == "GET":
            return 200, agent
        if rest[1:] == ["versions"] and method == "GET":
            configs = [e for e in self.ingested("agent_config") if e["agent"] in (agent["slug"], agent["id"])]
            versions = [
                {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, c["fingerprint"])), "number": i + 1, "label": None, "fingerprint": c["fingerprint"], "message": None, "created_at": now_iso()}
                for i, c in enumerate(configs)
            ]
            return 200, self._page(versions, query)
        raise ApiError(404, "No route")

    # datasets

    def _dataset(self, dataset_id: str) -> Dict[str, Any]:
        for dataset in self.datasets:
            if dataset["id"] == dataset_id:
                return dataset
        raise ApiError(404, "No dataset %s" % dataset_id)

    def _version_cases(self, dataset: Dict[str, Any], version: Any) -> Tuple[int, List[dict]]:
        number = dataset["latest_version"] if version in (None, "", "latest") else int(version)
        cases = self.cases.get(dataset["id"], {}).get(str(number))
        if cases is None:
            raise ApiError(404, "Dataset %s has no version %s" % (dataset["id"], version))
        return number, cases

    def _with_ids(self, cases: Any) -> List[dict]:
        if not isinstance(cases, list) or not all(isinstance(c, dict) for c in cases):
            raise ApiError(400, "cases is a list of objects")
        out = []
        for case in cases:
            case = copy.deepcopy(case)
            case.setdefault("id", str(uuid.uuid4()))
            case.setdefault("scenario", None)
            out.append(case)
        return out

    def _datasets(self, method: str, rest: List[str], query: Dict[str, str], body: Any) -> Tuple[int, Any]:
        if not rest:
            if method == "GET":
                items = self.datasets
                if query.get("agent"):
                    agent = self._agent(query["agent"])
                    items = [d for d in items if d["agent_id"] == agent["id"]]
                return 200, self._page(items, query)
            if method == "POST":
                if not isinstance(body, dict) or not body.get("agent") or not body.get("name"):
                    raise ApiError(400, "agent and name are required")
                agent = self._agent(body["agent"])
                dataset = {"id": str(uuid.uuid4()), "agent_id": agent["id"], "name": body["name"], "latest_version": 0, "case_count": 0, "updated_at": now_iso()}
                with self.lock:
                    self.datasets.append(dataset)
                    if body.get("cases"):
                        cases = self._with_ids(body["cases"])
                        self.cases[dataset["id"]] = {"1": cases}
                        dataset.update(latest_version=1, case_count=len(cases))
                return 201, dataset
        dataset = self._dataset(rest[0])
        if len(rest) == 1 and method == "GET":
            return 200, dataset
        if rest[1:] == ["cases"] and method == "GET":
            _, cases = self._version_cases(dataset, query.get("version"))
            return 200, self._page(cases, query)
        if rest[1:] == ["versions"] and method == "POST":
            if not isinstance(body, dict) or "cases" not in body:
                raise ApiError(400, "cases is required")
            cases = self._with_ids(body["cases"])
            with self.lock:
                number = int(dataset["latest_version"]) + 1
                self.cases.setdefault(dataset["id"], {})[str(number)] = cases
                dataset.update(latest_version=number, case_count=len(cases), updated_at=now_iso())
                version = {"dataset_id": dataset["id"], "number": number, "message": body.get("message"), "case_count": len(cases), "created_at": now_iso()}
                self.versions[dataset["id"]].append(version)
            return 201, version
        raise ApiError(404, "No route")

    # evaluations

    def _evaluation(self, evaluation_id: str) -> Dict[str, Any]:
        evaluation = self.evaluations.get(evaluation_id)
        if evaluation is None:
            raise ApiError(404, "No evaluation %s" % evaluation_id)
        return evaluation

    def _public(self, evaluation: Dict[str, Any]) -> Dict[str, Any]:
        return {k: copy.deepcopy(v) for k, v in evaluation.items() if not k.startswith("_")}

    def _evaluations(self, method: str, rest: List[str], query: Dict[str, str], body: Any) -> Tuple[int, Any]:
        if not rest:
            if method == "GET":
                items = list(self.evaluations.values())
                if query.get("agent"):
                    agent = self._agent(query["agent"])
                    items = [e for e in items if e["agent"]["id"] == agent["id"]]
                return 200, self._page([self._public(e) for e in items], query)
            if method == "POST":
                return self._create_evaluation(body)
        evaluation = self._evaluation(rest[0])
        action = rest[1] if len(rest) > 1 else None
        if action is None and method == "GET":
            return 200, self._read(evaluation)
        if action == "results" and method == "POST":
            return self._post_results(evaluation, body)
        if action == "results" and method == "GET":
            rows = list(self.results.get(evaluation["id"], {}).values())
            if evaluation.get("mode") == "local":
                rows = [r for r in rows if "verdict" in r]
            return 200, self._page(rows, query)
        if action == "complete" and method == "POST":
            with self.lock:
                if evaluation["status"] != "awaiting_results":
                    raise ApiError(409, "Evaluation is %s" % evaluation["status"])
                evaluation["status"] = "scoring"
                self._score(evaluation)
            return 200, self._public(evaluation)
        if action == "cancel" and method == "POST":
            with self.lock:
                if evaluation["status"] in ("completed", "failed", "cancelled"):
                    raise ApiError(409, "Evaluation is %s" % evaluation["status"])
                evaluation["status"] = "cancelled"
            return 200, self._public(evaluation)
        raise ApiError(404, "No route")

    def _create_evaluation(self, body: Any) -> Tuple[int, Any]:
        if not isinstance(body, dict) or not body.get("agent") or not body.get("dataset"):
            raise ApiError(400, "agent and dataset are required")
        mode = body.get("mode") or "remote"
        if mode not in ("local", "remote"):
            raise ApiError(400, "mode is local or remote")
        agent = self._agent(body["agent"])
        dataset = self._dataset(body["dataset"])
        number, cases = self._version_cases(dataset, body.get("dataset_version"))
        evaluation_id = str(uuid.uuid4())
        evaluation: Dict[str, Any] = {
            "id": evaluation_id,
            "status": "awaiting_results" if mode == "local" else "queued",
            "mode": mode,
            "name": body.get("name"),
            "agent": {"id": agent["id"], "slug": agent["slug"]},
            "dataset": {"id": dataset["id"], "version": number},
            "agent_version": body.get("agent_version"),
            "metrics": body.get("metrics"),
            "pass_rate": None,
            "counts": {"passed": 0, "partial": 0, "failed": 0, "errors": 0, "total": 0},
            "by_risk": {},
            "url": "https://app.caudals.com/agents/%s/evaluations/%s" % (agent["slug"], evaluation_id),
            "created_at": now_iso(),
            "started_at": None,
            "completed_at": None,
            "_cases": copy.deepcopy(cases),
        }
        with self.lock:
            self.evaluations[evaluation_id] = evaluation
            self.results[evaluation_id] = {}
        public = self._public(evaluation)
        if mode == "local":
            public["cases"] = copy.deepcopy(cases)
        return 201, public

    def _post_results(self, evaluation: Dict[str, Any], body: Any) -> Tuple[int, Any]:
        if not isinstance(body, dict) or not isinstance(body.get("results"), list):
            raise ApiError(400, "results is required")
        results = body["results"]
        if len(results) > 100:
            raise ApiError(400, "At most 100 results a call")
        known = {c["id"] for c in evaluation.get("_cases", [])}
        with self.lock:
            if evaluation["status"] != "awaiting_results":
                raise ApiError(409, "Evaluation is %s" % evaluation["status"])
            for result in results:
                if result.get("case_id") not in known:
                    raise ApiError(400, "Unknown case %s" % result.get("case_id"))
                self.results[evaluation["id"]][result["case_id"]] = copy.deepcopy(result)
        return 200, {"accepted": len(results)}

    def _score(self, evaluation: Dict[str, Any]) -> None:
        risks = {m["key"]: m["risk"] for m in self.fixtures["metrics"]}
        stored = self.results[evaluation["id"]]
        counts = {"passed": 0, "partial": 0, "failed": 0, "errors": 0, "total": 0}
        risk_scores: Dict[str, List[bool]] = defaultdict(list)
        for case in evaluation["_cases"]:
            result = stored.get(case["id"])
            if result is None:
                stored[case["id"]] = {"case_id": case["id"], "case_key": case.get("key"), "verdict": "not_scored", "scores": []}
                continue
            scores = result.get("scores") or []
            if result.get("error"):
                verdict = "error"
            elif not scores:
                verdict = "not_scored"
            elif all(s.get("passed") for s in scores):
                verdict = "pass"
            elif not any(s.get("passed") for s in scores):
                verdict = "fail"
            else:
                verdict = "partial"
            for score in scores:
                if score.get("metric") in risks:
                    risk_scores[risks[score["metric"]]].append(bool(score.get("passed")))
            result.update(case_key=case.get("key"), verdict=verdict)
            if verdict != "not_scored":
                counts["total"] += 1
                counts[{"pass": "passed", "partial": "partial", "fail": "failed", "error": "errors"}[verdict]] += 1
        evaluation["counts"] = counts
        evaluation["pass_rate"] = counts["passed"] / counts["total"] if counts["total"] else None
        evaluation["by_risk"] = {risk: sum(v) / len(v) for risk, v in risk_scores.items() if v}

    def _read(self, evaluation: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            status = evaluation["status"]
            if status == "scoring":
                self.reads[evaluation["id"]] += 1
                if self.reads[evaluation["id"]] > 1:
                    evaluation.update(status="completed", completed_at=now_iso())
                public = self._public(evaluation)
                if self.reads[evaluation["id"]] == 1:
                    public["status"] = "scoring"
                return public
            if evaluation.get("mode") == "remote" and status in ("queued", "running"):
                public = self._public(evaluation)
                if status == "queued":
                    evaluation.update(status="running", started_at=now_iso())
                else:
                    fixture = self.fixtures["evaluations"][0]
                    evaluation.update(
                        status="completed",
                        completed_at=now_iso(),
                        pass_rate=fixture["pass_rate"],
                        counts=copy.deepcopy(fixture["counts"]),
                        by_risk=copy.deepcopy(fixture["by_risk"]),
                    )
                    self.results[evaluation["id"]] = {
                        r["case_id"]: copy.deepcopy(r) for r in self.fixtures["evaluation_results"][fixture["id"]]
                    }
                return public
            return self._public(evaluation)

    # traces

    def _all_traces(self) -> List[Dict[str, Any]]:
        traces = {t["id"]: copy.deepcopy(t) for t in self.fixtures["traces"]}
        for event in self.ingested("trace"):
            event = dict(event)
            event.pop("type", None)
            traces[event["id"]] = event
        return list(traces.values())

    def _traces(self, rest: List[str], query: Dict[str, str]) -> Tuple[int, Any]:
        traces = self._all_traces()
        if rest:
            for trace in traces:
                if trace["id"] == rest[0]:
                    spans = [e for e in self.ingested("span") if e["trace_id"] == trace["id"]]
                    feedback = [e for e in self.ingested("feedback") if e["trace_id"] == trace["id"]]
                    return 200, dict(trace, spans=spans, feedback=feedback)
            raise ApiError(404, "No trace %s" % rest[0])
        if query.get("agent"):
            agent = self._agent(query["agent"])
            traces = [t for t in traces if t.get("agent") in (agent["slug"], agent["id"])]
        if query.get("environment"):
            traces = [t for t in traces if (t.get("environment") or "production") == query["environment"]]
        if query.get("since"):
            traces = [t for t in traces if t["started_at"] > query["since"]]
        order = query.get("order") or "desc"
        if order not in ("asc", "desc"):
            raise ApiError(400, "order is asc or desc")
        traces.sort(key=lambda t: t["started_at"], reverse=order == "desc")
        return 200, self._page(traces, query)


if __name__ == "__main__":
    mock = MockAPI()
    print(mock.url, flush=True)
    threading.Thread(target=mock.server.serve_forever, daemon=True).start()
    sys.stdin.read()  # until the suite that started it goes away
