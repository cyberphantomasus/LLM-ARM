"""Helpers for the web-interface tests."""

from __future__ import annotations

import asyncio
import json
import time

from fakes import ScriptedChat

BIN = {"x": 0.45, "y": -0.32}
RED_TO_BIN = [
    [("get_scene", {})],
    [("pick", {"object_name": "red_cube"})],
    [("place", BIN)],
    "Done.",
]
LOOK = [[("get_scene", {})], "Looked."]


class Hang:
    """Plays ``steps`` like ScriptedChat, then never answers again (until cancelled)."""

    def __init__(self, *steps):
        self.script = ScriptedChat(list(steps))

    async def chat(self, **kwargs):
        if len(self.script.calls) < len(self.script.steps):
            return await self.script.chat(**kwargs)
        await asyncio.Event().wait()


def wait_event(session, type_, timeout=60, **fields):
    """Every event so far, up to the first of ``type_`` whose ``fields`` match."""
    deadline = time.monotonic() + timeout
    while True:
        events = [event for _, event in session.events.since(0)]
        for i, event in enumerate(events):
            if event["type"] == type_ and all(event.get(k) == v for k, v in fields.items()):
                return events[: i + 1]
        if time.monotonic() > deadline:
            raise AssertionError(f"no {type_} {fields}; got {[e['type'] for e in events]}")
        time.sleep(0.01)


def tool_result(events, run, name):
    """The parsed result of the first tool call in ``run``, which must be ``name``."""
    call = next(e for e in events if e["type"] == "tool_call" and e["run"] == run)
    assert call["name"] == name
    return json.loads(call["result"])
