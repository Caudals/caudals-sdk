"""What the command line prints, and how it reports a wrong use of it."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Sequence


class UsageError(Exception):
    pass


def _print(stream: Any, text: str) -> bool:
    try:
        stream.write(text)
        stream.flush()
        return True
    except BrokenPipeError:
        # `caudals … | head` closes the pipe before the end. The command still ends with its own exit code.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())
        except (OSError, ValueError):
            pass
        return False


def err(message: str) -> None:
    _print(sys.stderr, message + "\n")


def write(text: str) -> bool:
    """False when nobody reads the output any more."""
    return _print(sys.stdout, text)


def out(message: str = "") -> bool:
    return write(message + "\n")


def print_json(value: Any) -> None:
    out(json.dumps(value, ensure_ascii=False, indent=2))


def percent(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return "%.1f%%" % (float(value) * 100)
    except (TypeError, ValueError):
        return str(value)


def table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> None:
    cells = [[("-" if c is None or c == "" else str(c)) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    out("  ".join(h.upper().ljust(widths[i]) for i, h in enumerate(headers)).rstrip())
    for row in cells:
        out("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())


def short(value: Any, width: int = 60) -> str:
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
