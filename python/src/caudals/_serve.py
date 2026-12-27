"""``caudals serve my_agent.py``: the functions with ``@caudals.playground``
wait here for questions. This asks Caudals for work, so nothing on this
computer is open to the internet."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import signal
import socket
import sys
import threading
import time
import traceback
from typing import Any, Callable, Dict, List

from . import _playground
from ._client import CaudalsAPIError, CaudalsConnectionError, Client
from ._output import UsageError, err, short

WAIT_S = 20
BUSY_S = 15


def load(target: str) -> None:
    """Imports a file, or a module such as ``my_package.agent``."""
    folder = os.path.dirname(os.path.abspath(target)) if target.endswith(".py") else os.getcwd()
    if folder not in sys.path:
        sys.path.insert(0, folder)
    if target.endswith(".py") and not os.path.isfile(target):
        raise UsageError("Cannot read %s" % target)
    try:
        if target.endswith(".py"):
            name = os.path.splitext(os.path.basename(target))[0]
            spec = importlib.util.spec_from_file_location(name, target)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        else:
            importlib.import_module(target)
    except _playground.PlaygroundError as exc:
        raise UsageError(str(exc))
    except Exception:
        traceback.print_exc()
        raise UsageError("%s did not load" % target)


def _computer() -> str:
    return (socket.gethostname().split(".")[0] or "This computer")[:80]


class Server:
    def __init__(self, client: Client, programs: Dict[str, "_playground.Program"], agent: str, at_once: int, sleep: Callable[[float], None] = time.sleep) -> None:
        self.client = client
        self.programs = programs  # by the id Caudals gave each one
        self.agent = agent
        self.at_once = at_once
        self.sleep = sleep
        self._busy = 0
        self._free = threading.Condition()

    def ids(self) -> List[str]:
        return list(self.programs)

    def step(self) -> None:
        """Asks for work once, and starts what comes."""
        with self._free:
            if self._busy >= self.at_once:
                self._free.wait(BUSY_S)
            most = self.at_once - self._busy
        body = {"programs": self.ids(), "most": most, "wait": WAIT_S if most else 0}
        for call in (self.client.request("POST", "/programs/next", json_body=body) or {}).get("calls") or []:
            with self._free:
                self._busy += 1
            threading.Thread(target=self._answer, args=(call,), daemon=True).start()

    def _answer(self, call: Dict[str, Any]) -> None:
        program = self.programs[call["program"]]
        try:
            answer = program.run(call, self.agent)
            err("%s  %.1fs  %s" % (program.name, answer["ms"] / 1000, answer["error"] if "error" in answer else short({"messages": call.get("messages")}, 60)))
            try:
                self.client.request("POST", "/programs/calls/" + call["id"], json_body=answer)
            except CaudalsAPIError as exc:
                if exc.status != 404:  # nobody waits for it any more
                    err("The answer was not taken: %s" % exc.message)
            except CaudalsConnectionError as exc:
                err("The answer was not sent: %s" % exc)
        finally:
            with self._free:
                self._busy -= 1
                self._free.notify()

    def forever(self) -> None:
        pause = 1.0
        while True:
            try:
                self.step()
                pause = 1.0
            except (CaudalsConnectionError, CaudalsAPIError) as exc:
                if isinstance(exc, CaudalsAPIError) and exc.status != 429 and exc.status < 500:
                    raise
                err("Caudals did not answer (%s). Trying again in %d s" % (exc.message if isinstance(exc, CaudalsAPIError) else exc, pause))
                self.sleep(pause)
                pause = min(pause * 2, 30.0)

    def stop(self) -> None:
        try:
            self.client.request("POST", "/programs/stop", json_body={"programs": self.ids()})
        except Exception:  # it notices by itself within a minute
            pass


def _stopped(*_: Any) -> None:
    raise KeyboardInterrupt


def cmd_serve(args: argparse.Namespace) -> int:
    if not 1 <= args.at_once <= 32:
        raise UsageError("--at-once goes from 1 to 32")
    for name, value in (("CAUDALS_API_KEY", getattr(args, "api_key", None)), ("CAUDALS_BASE_URL", getattr(args, "base_url", None))):
        if value:  # what the file traces goes to the same place
            os.environ[name] = value
    load(args.file)
    from ._sdk import flush, get_sdk

    found = _playground.programs()
    if not found:
        raise UsageError("%s has no function with @caudals.playground" % args.file)
    agent = args.agent or get_sdk().settings.agent
    if not agent:
        raise UsageError("Say the agent: --agent, or caudals.init(agent=...) in the file")
    client = Client(api_key=getattr(args, "api_key", None), base_url=getattr(args, "base_url", None), timeout=WAIT_S + 20)
    made = client.request("POST", "/programs", json_body={"agent": agent, "computer": args.name or _computer(), "programs": [p.offer() for p in found]})
    by_name = {p.name: p for p in found}
    server = Server(client, {p["id"]: by_name[p["name"]] for p in made["programs"]}, made["agent"]["slug"], args.at_once)
    err("%s ready in the playground of %s: %s" % (", ".join(by_name) + (" is" if len(found) == 1 else " are"), made["agent"]["name"], made["url"]))
    err("Leave this running. Ctrl-C to stop.")
    here = threading.current_thread() is threading.main_thread()  # only there can it hear a signal
    before = signal.signal(signal.SIGTERM, _stopped) if here else None
    try:
        server.forever()
    except KeyboardInterrupt:
        err("Stopped")
    finally:
        if here:
            signal.signal(signal.SIGTERM, before or signal.SIG_DFL)
        server.stop()
        flush()
    return 0


def add_serve(commands: Any, common: argparse.ArgumentParser) -> None:
    serve = commands.add_parser("serve", parents=[common], help="run your functions with @caudals.playground from the playground")
    serve.add_argument("file", help="such as my_agent.py, or my_package.agent")
    serve.add_argument("--agent", help="agent slug or id (default: the one of caudals.init)")
    serve.add_argument("--name", help="what to call this computer (default: its name)")
    serve.add_argument("--at-once", type=int, default=4, metavar="N", help="questions to answer at the same time (default: 4)")
    serve.set_defaults(func=cmd_serve)
