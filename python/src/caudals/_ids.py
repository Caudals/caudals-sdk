"""Client-generated ids, so a retried batch never duplicates data."""

from __future__ import annotations

import os
import re
import uuid

_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")


def new_trace_id() -> str:
    """A W3C trace id: 32 lowercase hex characters, never all zeros."""
    while True:
        value = os.urandom(16).hex()
        if value != "0" * 32:
            return value


def new_span_id() -> str:
    """A W3C span id: 16 lowercase hex characters, never all zeros."""
    while True:
        value = os.urandom(8).hex()
        if value != "0" * 16:
            return value


def new_uuid() -> str:
    return str(uuid.uuid4())


def normalize_trace_id(value: object) -> str:
    """Accept a W3C trace id, a UUID, or a framework id such as ``trace_<hex>``.

    Anything else is hashed into a stable 32-hex id, so the same input always
    maps to the same trace."""
    text = str(value).strip().lower()
    if text.startswith("trace_"):
        text = text[len("trace_"):]
    compact = text.replace("-", "")
    if _HEX32.match(compact):
        return compact
    return uuid.uuid5(uuid.NAMESPACE_URL, "caudals:trace:" + str(value)).hex


def normalize_span_id(value: object) -> str:
    """Map a foreign span id to a 16-hex W3C span id, stably."""
    text = str(value).strip().lower()
    if _HEX16.match(text):
        return text
    return uuid.uuid5(uuid.NAMESPACE_URL, "caudals:span:" + str(value)).hex[:16]
