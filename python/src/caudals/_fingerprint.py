"""Agent configuration fingerprints: SHA-256 hex of the RFC 8785 (JCS)
canonical JSON of every ``agent_config`` field except ``type`` and
``fingerprint``, with null and absent fields left out. The TypeScript SDK
produces the same bytes (see ``testdata/fingerprint-vectors.json``)."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from typing import Any, Dict


def _number(value: Any) -> str:
    if isinstance(value, bool):
        raise TypeError("booleans are not numbers")
    if isinstance(value, int):
        return str(value)
    if math.isnan(value) or math.isinf(value):
        raise ValueError("NaN and Infinity are not valid JSON")
    if value == 0:
        return "0"
    if value < 0:
        return "-" + _number(-value)
    # The shortest round-trip digits, laid out the way ECMAScript prints them.
    _, digit_tuple, exponent = Decimal(repr(value)).as_tuple()
    digits = "".join(str(d) for d in digit_tuple)
    stripped = digits.rstrip("0")
    exponent += len(digits) - len(stripped)
    digits = stripped.lstrip("0") or "0"
    k = len(digits)
    n = exponent + k
    if k <= n <= 21:
        return digits + "0" * (n - k)
    if 0 < n <= 21:
        return digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return "0." + "0" * (-n) + digits
    e = n - 1
    mantissa = digits[0] + ("." + digits[1:] if k > 1 else "")
    return mantissa + "e" + ("+" if e >= 0 else "-") + str(abs(e))


def canonical_json(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return _number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical_json(v) for v in value) + "]"
    if isinstance(value, dict):
        items = sorted(((str(k), v) for k, v in value.items()), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + canonical_json(v) for k, v in items) + "}"
    raise TypeError("cannot canonicalize %s" % type(value).__name__)


def fingerprint(fields: Dict[str, Any]) -> str:
    clean = {k: v for k, v in fields.items() if v is not None and k not in ("type", "fingerprint")}
    return hashlib.sha256(canonical_json(clean).encode("utf-8")).hexdigest()
