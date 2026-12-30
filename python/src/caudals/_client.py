"""A small client for the Caudals REST API. Unlike tracing, its
methods raise :class:`CaudalsAPIError` so scripts and CI jobs stop on failure."""

from __future__ import annotations

import json
import re
import urllib.parse
from typing import Any, Dict, Iterator, List, Optional

from . import _http
from ._config import resolve_api_key, resolve_base_url
from ._ids import new_uuid

_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


class CaudalsError(Exception):
    """Base class for errors raised by ``evaluate``, the REST client and the CLI."""


class CaudalsAPIError(CaudalsError):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        details: Optional[list] = None,
        request_id: Optional[str] = None,
    ) -> None:
        self.status = status
        self.code = code
        self.message = message
        self.details = details or []
        self.request_id = request_id
        text = "%s %s: %s" % (status, code, message)
        if request_id:
            text += " (request %s)" % request_id
        super().__init__(text)


class CaudalsConnectionError(CaudalsError):
    pass


def not_the_api(base_url: str) -> str:
    return "%s did not answer with JSON, so it is not the Caudals API: check the base URL (--base-url, base_url or CAUDALS_BASE_URL)." % base_url


def is_uuid(value: str) -> bool:
    return bool(_UUID.match(str(value)))


class Client:
    """``Client(api_key=None, base_url=None)``: the REST API with retries on
    429, 5xx and network errors, and an ``Idempotency-Key`` on every write."""

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, timeout: float = 30.0) -> None:
        self.api_key = resolve_api_key(api_key)
        self.base_url = resolve_base_url(base_url)
        self.timeout = timeout

    # -- plumbing ---------------------------------------------------------

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Any = None,
        content: Optional[bytes] = None,
        content_type: str = "application/octet-stream",
        idempotency_key: Optional[str] = None,
    ) -> Any:
        """``json_body`` is sent as JSON; ``content`` as it is, such as a document."""
        if not self.api_key:
            raise CaudalsAPIError(
                401,
                "unauthenticated",
                "No API key. Set CAUDALS_API_KEY, pass api_key, or run `caudals login`.",
            )
        url = self.base_url + "/v1" + path
        if params:
            clean = {k: v for k, v in params.items() if v is not None}
            if clean:
                url += ("&" if "?" in path else "?") + urllib.parse.urlencode(clean)
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Accept": "application/json",
            "User-Agent": _http.USER_AGENT,
        }
        body = None
        if json_body is not None:
            body, extra = _http.encode_json(json_body)
            headers.update(extra)
        elif content is not None:
            body = content
            headers["Content-Type"] = content_type
        if method.upper() != "GET":
            headers["Idempotency-Key"] = idempotency_key or new_uuid()
        try:
            resp = _http.send(
                lambda: _http.request(method, url, headers=headers, body=body, timeout=self.timeout)
            )
        except _http.TransportError as exc:
            raise CaudalsConnectionError("Could not reach %s: %s" % (self.base_url, exc)) from exc
        if not resp.ok:
            raise _api_error(resp)
        if not resp.body.strip():
            return None
        try:
            return resp.json()
        except ValueError:
            # A proxy, or a website at the wrong address, answers 200 with a page. That is not an empty answer.
            raise CaudalsError(not_the_api(self.base_url)) from None

    def paginate(self, path: str, params: Optional[Dict[str, Any]] = None, limit: int = 200) -> Iterator[Dict[str, Any]]:
        query = dict(params or {})
        query["limit"] = limit
        cursor = None
        while True:
            if cursor:
                query["cursor"] = cursor
            page = self.request("GET", path, params=query) or {}
            for item in page.get("data") or []:
                yield item
            cursor = page.get("next_cursor")
            if not cursor:
                return

    # -- identity and agents ----------------------------------------------

    def me(self) -> Dict[str, Any]:
        return self.request("GET", "/me")

    def list_agents(self) -> List[Dict[str, Any]]:
        return list(self.paginate("/agents"))

    def get_agent(self, agent: str) -> Dict[str, Any]:
        return self.request("GET", "/agents/" + _seg(agent))

    def create_agent(self, name: str, slug: Optional[str] = None, description: Optional[str] = None, channel: Optional[str] = None) -> Dict[str, Any]:
        body = {"name": name, "slug": slug, "description": description, "channel": channel}
        return self.request("POST", "/agents", json_body={k: v for k, v in body.items() if v is not None})

    def list_agent_versions(self, agent: str) -> List[Dict[str, Any]]:
        return list(self.paginate("/agents/%s/versions" % _seg(agent)))

    # -- datasets ---------------------------------------------------------

    def list_datasets(self, agent: Optional[str] = None) -> List[Dict[str, Any]]:
        return list(self.paginate("/datasets", {"agent": agent}))

    def get_dataset(self, dataset_id: str) -> Dict[str, Any]:
        return self.request("GET", "/datasets/" + _seg(dataset_id))

    def resolve_dataset(self, dataset: str, agent: Optional[str] = None) -> Dict[str, Any]:
        """A dataset by id, or by name among the agent's datasets."""
        if is_uuid(dataset):
            return self.get_dataset(dataset)
        candidates = self.list_datasets(agent)
        matches = [d for d in candidates if d.get("name") == dataset or d.get("id") == dataset]
        if not matches:
            where = " of agent %s" % agent if agent else ""
            raise CaudalsAPIError(404, "not_found", "No dataset named %r%s." % (dataset, where))
        if len(matches) > 1:
            raise CaudalsAPIError(
                409, "conflict", "Several datasets are named %r; pass the dataset id or --agent." % dataset
            )
        return matches[0]

    def list_cases(self, dataset_id: str, version: Any = "latest") -> List[Dict[str, Any]]:
        return list(self.paginate("/datasets/%s/cases" % _seg(dataset_id), {"version": version or "latest"}))

    def create_dataset(self, agent: str, name: str, description: Optional[str] = None, cases: Optional[list] = None) -> Dict[str, Any]:
        body: Dict[str, Any] = {"agent": agent, "name": name}
        if description:
            body["description"] = description
        if cases is not None:
            body["cases"] = cases
        return self.request("POST", "/datasets", json_body=body)

    def publish_dataset_version(self, dataset_id: str, cases: list, message: Optional[str] = None) -> Dict[str, Any]:
        body: Dict[str, Any] = {"cases": cases}
        if message:
            body["message"] = message
        return self.request("POST", "/datasets/%s/versions" % _seg(dataset_id), json_body=body)

    # -- evaluations ------------------------------------------------------

    def create_evaluation(self, **fields: Any) -> Dict[str, Any]:
        body = {k: v for k, v in fields.items() if v is not None}
        return self.request("POST", "/evaluations", json_body=body)

    def post_results(self, evaluation_id: str, results: list, idempotency_key: Optional[str] = None) -> Any:
        return self.request(
            "POST",
            "/evaluations/%s/results" % _seg(evaluation_id),
            json_body={"results": results},
            idempotency_key=idempotency_key,
        )

    def complete_evaluation(self, evaluation_id: str) -> Dict[str, Any]:
        return self.request("POST", "/evaluations/%s/complete" % _seg(evaluation_id), json_body={})

    def cancel_evaluation(self, evaluation_id: str) -> Dict[str, Any]:
        return self.request("POST", "/evaluations/%s/cancel" % _seg(evaluation_id), json_body={})

    def get_evaluation(self, evaluation_id: str) -> Dict[str, Any]:
        return self.request("GET", "/evaluations/" + _seg(evaluation_id))

    def list_evaluations(self, agent: Optional[str] = None) -> List[Dict[str, Any]]:
        return list(self.paginate("/evaluations", {"agent": agent}))

    def list_results(self, evaluation_id: str) -> List[Dict[str, Any]]:
        return list(self.paginate("/evaluations/%s/results" % _seg(evaluation_id)))

    # -- traces and metrics -----------------------------------------------

    def list_traces(self, agent: Optional[str] = None, environment: Optional[str] = None, since: Optional[str] = None, order: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
        return self.request(
            "GET",
            "/traces",
            params={"agent": agent, "environment": environment, "since": since, "order": order, "limit": limit},
        )

    def get_trace(self, trace_id: str) -> Dict[str, Any]:
        return self.request("GET", "/traces/" + _seg(trace_id))

    def list_metrics(self) -> List[Dict[str, Any]]:
        return list(self.paginate("/metrics"))


def _seg(value: Any) -> str:
    return urllib.parse.quote(str(value), safe="")


def _api_error(resp: _http.Response) -> CaudalsAPIError:
    code, message, details = "http_%d" % resp.status, "", []
    try:
        payload = resp.json() or {}
        err = payload.get("error") or {}
        code = err.get("code") or code
        message = err.get("message") or ""
        details = err.get("details") or []
    except (ValueError, AttributeError):
        message = resp.body[:300].decode("utf-8", errors="replace")
    if not message:
        message = {
            401: "The API key is missing or invalid.",
            403: "The API key lacks the scope for this call.",
            404: "Not found.",
            429: "Rate limited.",
        }.get(resp.status, "Request failed.")
    return CaudalsAPIError(resp.status, code, message, details, resp.request_id)


def pretty(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
