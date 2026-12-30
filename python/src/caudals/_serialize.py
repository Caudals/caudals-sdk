"""Turn arbitrary Python objects into JSON-safe values, cut long strings and
format timestamps."""

from __future__ import annotations

import base64
import dataclasses
import datetime as _dt
import decimal
import enum
import json
import math
import time
import uuid
from collections.abc import Mapping
from typing import Any, Optional

from ._live import name_of_live

MAX_STRING_BYTES = 256 * 1024
TRUNCATION_MARK = "…[truncated]"
_MAX_DEPTH = 24
_MAX_ITEMS = 5000


def now() -> float:
    return time.time()


def iso(ts: Optional[float]) -> Optional[str]:
    """ISO 8601 in UTC with milliseconds: ``2026-12-19T09:12:03.120Z``."""
    if ts is None:
        return None
    millis = int(round(ts * 1000))
    seconds, ms = divmod(millis, 1000)
    stamp = _dt.datetime.fromtimestamp(seconds, tz=_dt.timezone.utc)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % ms


def parse_iso(value: Any) -> Optional[float]:
    """Parse an ISO 8601 string or datetime into epoch seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_dt.timezone.utc)
        return value.timestamp()
    try:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        stamp = _dt.datetime.fromisoformat(text)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=_dt.timezone.utc)
        return stamp.timestamp()
    except Exception:
        return None


def truncate_string(text: str) -> str:
    """Cut a string to 256 KB of UTF-8, marking the cut."""
    if len(text) * 4 <= MAX_STRING_BYTES:
        return text
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= MAX_STRING_BYTES:
        return text
    keep = MAX_STRING_BYTES - len(TRUNCATION_MARK.encode("utf-8"))
    return raw[:keep].decode("utf-8", errors="ignore") + TRUNCATION_MARK


def _is_sentinel(obj: Any) -> bool:
    # openai/anthropic NOT_GIVEN and Omit, pydantic undefined markers
    name = type(obj).__name__
    return name in ("NotGiven", "Omit", "PydanticUndefinedType", "_Unset", "UnsetType")


def is_given(obj: Any) -> bool:
    return obj is not None and not _is_sentinel(obj)


def to_jsonable(obj: Any, _depth: int = 0, _seen: Optional[set] = None) -> Any:
    """A JSON-safe copy of ``obj``. Never raises; unknown objects become their
    ``repr``. Strings are not cut here: see :func:`truncate`."""
    try:
        return _convert(obj, _depth, _seen if _seen is not None else set())
    except Exception:
        try:
            return repr(obj)[:2000]
        except Exception:
            return "<unserializable>"


def _convert(obj: Any, depth: int, seen: set) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        return obj
    if _is_sentinel(obj):
        return None
    if depth > _MAX_DEPTH:
        return "<max depth>"
    if isinstance(obj, (bytes, bytearray, memoryview)):
        size = len(obj)
        return "<%d bytes>" % size
    if isinstance(obj, (_dt.datetime, _dt.date, _dt.time)):
        return obj.isoformat()
    if isinstance(obj, (uuid.UUID, decimal.Decimal)):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return _convert(obj.value, depth + 1, seen)
    if isinstance(obj, _dt.timedelta):
        return obj.total_seconds()

    if type(obj) not in (dict, list, tuple, set):
        live = name_of_live(obj)
        if live is not None:
            return live

    key = id(obj)
    if key in seen:
        return "<cycle>"
    seen.add(key)
    try:
        if isinstance(obj, Mapping):
            out = {}
            for index, (k, v) in enumerate(obj.items()):
                if index >= _MAX_ITEMS:
                    out["…"] = "%d more items" % (len(obj) - _MAX_ITEMS)
                    break
                out[k if isinstance(k, str) else str(k)] = _convert(v, depth + 1, seen)
            return out
        if isinstance(obj, (list, tuple, set, frozenset)):
            items = list(obj)
            out_list = [_convert(v, depth + 1, seen) for v in items[:_MAX_ITEMS]]
            if len(items) > _MAX_ITEMS:
                out_list.append("… %d more items" % (len(items) - _MAX_ITEMS))
            return out_list
        # pydantic v2, then v1
        dump = getattr(obj, "model_dump", None)
        if callable(dump) and not isinstance(obj, type):
            try:
                return _convert(dump(mode="json", exclude_none=True), depth + 1, seen)
            except TypeError:
                return _convert(dump(), depth + 1, seen)
            except Exception:
                pass
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {
                f.name: _convert(getattr(obj, f.name, None), depth + 1, seen)
                for f in dataclasses.fields(obj)
            }
        for method in ("to_dict", "dict", "to_json_dict"):
            fn = getattr(obj, method, None)
            if callable(fn) and not isinstance(obj, type):
                try:
                    value = fn()
                except Exception:
                    continue
                if isinstance(value, (Mapping, list)):
                    return _convert(value, depth + 1, seen)
        tolist = getattr(obj, "tolist", None)  # numpy arrays and scalars
        if callable(tolist):
            try:
                return _convert(tolist(), depth + 1, seen)
            except Exception:
                pass
        if hasattr(obj, "__dict__") and not isinstance(obj, type) and not callable(obj):
            data = {k: v for k, v in vars(obj).items() if not k.startswith("_")}
            if data:
                return {k: _convert(v, depth + 1, seen) for k, v in data.items()}
        return repr(obj)[:2000]
    finally:
        seen.discard(key)


def truncate(value: Any) -> Any:
    """Cut every string inside a JSON-safe value to 256 KB."""
    if isinstance(value, str):
        return truncate_string(value)
    if isinstance(value, dict):
        return {k: truncate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [truncate(v) for v in value]
    return value


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str, allow_nan=False)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
