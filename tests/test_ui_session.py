import asyncio
import io
import json
import time

import ollama
import pytest
from fakes import ScriptedChat
from PIL import Image

from llm_arm.ui.session import CAMERAS, SessionBusy, SimSession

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


@pytest.fixture
def make_session(rendering):
    sessions = []

    def make(*chats, **kwargs):
        clients = iter(chats)
        # Few, small frames: rendering costs 15-50 ms a frame on a laptop GPU.
        options = {"realtime": False, "width": 320, "height": 240, "fps": 2, **kwargs}
        session = SimSession(chat_client_factory=lambda model: next(clients), **options)
        session.start()
        sessions.append(session)
        return session

    yield make
    for session in sessions:
        session.close()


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
    call = next(e for e in events if e["type"] == "tool_call" and e["run"] == run)
    assert call["name"] == name
    return json.loads(call["result"])


def test_start_publishes_a_frame(rendering):
    session = SimSession(realtime=False)
    session.start()
    try:
        _, jpeg = session.frames.latest()
        assert Image.open(io.BytesIO(jpeg)).size == (800, 600)
        assert session.state() == {
            "status": "idle", "run": 0, "model": None, "instruction": None, "camera": "angled",
        }  # fmt: skip
        assert session.events.since(0)[-1][1] == {"type": "state", **session.state()}
    finally:
        session.close()


def test_run_streams_events_and_moves_the_cube(make_session):
    session = make_session(ScriptedChat(RED_TO_BIN))
    assert session.run("Put the red cube in the bin.", "fake") == 1
    events = wait_event(session, "run_finished", run=1)
    steps = [(e["type"], e.get("name")) for e in events if e["type"] != "state"]
    assert steps == [
        ("run_started", None),
        *[
            step
            for name in ("get_scene", "pick", "place")
            for step in (("model_request", None), ("tool_start", name), ("tool_call", name))
        ],
        ("model_request", None),
        ("assistant", None),
        ("run_finished", None),
    ]
    assert all(e["run"] == 1 for e in events if e["type"] != "state")
    started, finished = events[1], events[-1]
    assert started["model"] == "fake" and started["instruction"] == "Put the red cube in the bin."
    assert finished["stop_reason"] == "final_answer" and finished["final_message"] == "Done."
    assert (finished["turns"], finished["tool_calls"], finished["tool_errors"]) == (4, 3, 0)
    place = [e for e in events if e["type"] == "tool_call" and e["name"] == "place"][0]
    assert "in the bin" in json.loads(place["result"])["message"]
    assert session.state()["status"] == "idle"
    assert wait_event(session, "state", status="idle", run=1)


def test_second_run_is_refused_while_busy(make_session):
    session = make_session(Hang(), ScriptedChat(["Nothing to do."]))
    session.run("Wait.", "fake")
    wait_event(session, "model_request", run=1)
    assert session.state()["status"] == "running"
    with pytest.raises(SessionBusy):
        session.run("Again.", "fake")
    assert session.stop() is True
    assert session.state()["status"] in ("stopping", "idle")
    assert wait_event(session, "run_finished", run=1)[-1]["stop_reason"] == "stopped"
    assert session.state()["status"] == "idle"
    assert session.run("Next.", "fake") == 2
    assert wait_event(session, "run_finished", run=2)[-1]["stop_reason"] == "final_answer"


def test_stop_while_idle_returns_false(make_session):
    assert make_session().stop() is False


@pytest.mark.slow
def test_stop_during_a_motion_lets_it_finish(make_session):
    session = make_session(
        Hang([("pick", {"object_name": "red_cube"})]), ScriptedChat(LOOK), realtime=True
    )
    session.run("Pick up the red cube.", "fake")
    wait_event(session, "tool_start", name="pick")
    started = time.monotonic()
    assert session.stop()
    assert wait_event(session, "run_finished", run=1)[-1]["stop_reason"] == "stopped"
    assert time.monotonic() - started > 1  # the pick ran on at real speed
    session.run("Look.", "fake")
    scene = tool_result(wait_event(session, "run_finished", run=2), 2, "get_scene")
    assert scene["gripper"]["holding"] == "red_cube"  # finished, not abandoned halfway


def test_reset_restores_the_layout(make_session):
    session = make_session(ScriptedChat(RED_TO_BIN), ScriptedChat(LOOK))
    session.run("Put the red cube in the bin.", "fake")
    wait_event(session, "run_finished", run=1)
    frame = session.frames.latest()[0]
    session.reset().result(timeout=30)
    assert session.frames.latest()[0] > frame
    assert wait_event(session, "scene_reset")
    session.run("Look.", "fake")
    scene = tool_result(wait_event(session, "run_finished", run=2), 2, "get_scene")
    red = next(o for o in scene["objects"] if o["name"] == "red_cube")
    assert red["on"] == "table" and not red["in_bin"]
    assert red["position"][:2] == pytest.approx([0.42, -0.08], abs=0.005)


def test_reset_while_running_is_refused(make_session):
    session = make_session(Hang())
    session.run("Wait.", "fake")
    wait_event(session, "model_request", run=1)
    with pytest.raises(SessionBusy):
        session.reset()
    session.stop()
    wait_event(session, "run_finished", run=1)


def test_camera_switch_renders_a_new_frame(make_session):
    session = make_session()
    seq, before = session.frames.latest()
    session.set_camera("top")
    deadline = time.monotonic() + 10
    while session.frames.latest()[0] == seq and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session.frames.latest()[1] != before
    assert session.state()["camera"] == "top"
    assert wait_event(session, "state", camera="top")
    with pytest.raises(ValueError, match="front"):
        session.set_camera("selfie")
    assert set(CAMERAS) == {"angled", "front", "top"}


def test_model_error_is_reported(make_session):
    session = make_session(ScriptedChat([ollama.ResponseError("model 'nope' not found", 404)]))
    session.run("Anything.", "nope")
    finished = wait_event(session, "run_finished", run=1)[-1]
    assert finished["stop_reason"] == "model_error"
    assert "not found" in finished["final_message"]


def test_close_during_a_motion_is_quick(make_session):
    session = make_session(Hang([("pick", {"object_name": "red_cube"})]), realtime=True)
    session.run("Pick up the red cube.", "fake")
    wait_event(session, "tool_start", name="pick")
    started = time.monotonic()
    session.close()
    assert time.monotonic() - started < 3  # the pick finishes at once instead of in real time
    assert wait_event(session, "run_finished", run=1)[-1]["stop_reason"] == "stopped"


def test_start_reports_a_renderer_failure(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no OpenGL here")

    monkeypatch.setattr("llm_arm.ui.session.mujoco.Renderer", broken)
    session = SimSession()
    with pytest.raises(RuntimeError, match="no OpenGL here"):
        session.start()
    session.close()


def test_unknown_camera_is_refused_up_front():
    with pytest.raises(ValueError, match="angled"):
        SimSession(camera="selfie")
