import functools
import os
import subprocess
import sys

import pytest

_PROBE = """
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size="0.1"/></worldbody></mujoco>')
r = mujoco.Renderer(m, 16, 16)
r.update_scene(mujoco.MjData(m))
r.render()
print("ok")
"""


@functools.cache
def _rendering_available() -> tuple[bool, str]:
    # Probe in a subprocess: a missing OpenGL driver can crash the interpreter, not just raise.
    try:
        out = subprocess.run(
            [sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=120
        )
    except subprocess.TimeoutExpired:
        return False, "timed out creating an OpenGL context"
    if out.returncode == 0 and "ok" in out.stdout:
        return True, ""
    lines = out.stderr.strip().splitlines()
    return False, lines[-1] if lines else f"exit code {out.returncode}"


@pytest.fixture
def rendering():
    """Skip (or fail, with LLM_ARM_REQUIRE_RENDERING=1) when offscreen rendering is unavailable."""
    ok, why = _rendering_available()
    if not ok:
        message = f"no usable OpenGL context for offscreen rendering: {why}"
        if os.environ.get("LLM_ARM_REQUIRE_RENDERING") == "1":
            pytest.fail(message)
        pytest.skip(message)


@pytest.fixture
def env():
    from llm_arm.sim.env import ArmEnv

    return ArmEnv()


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def make_session(rendering):
    """Start SimSessions whose successive runs use the given chat clients; closes them after."""
    from llm_arm.ui.session import SimSession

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
