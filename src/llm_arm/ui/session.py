"""The simulation behind the web page: one thread owns the physics, the camera and the agent.

MuJoCo's OpenGL context belongs to the thread that created it, and the MCP tools step the
physics on the event loop that hosts the server. So a single background thread runs an
event loop that hosts the in-process MCP server, the agent and the renderer. Other threads
send it commands through ``SimSession``'s methods and read what it publishes from the
``events`` and ``frames`` feeds.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

import mujoco
from mcp import Client

from llm_arm.agent.agent import ChatClient, Event, OllamaAgent
from llm_arm.server.mcp_server import create_server
from llm_arm.server.skills import RobotSkills
from llm_arm.sim.env import ArmEnv
from llm_arm.ui.feed import Feed
from llm_arm.ui.live import LiveView, encode_jpeg

CAMERAS = ("angled", "front", "top")


class SessionBusy(Exception):
    """The arm is busy with a run."""


class SimSession:
    """The simulated arm, its live camera and the agent that drives it, on one thread.

    ``events`` carries dicts with a ``type``:

    - ``state``: the new state, whenever it changes (see ``state()``);
    - ``run_started``, then the agent's own events (``model_request``, ``tool_start``,
      ``tool_call``, ``assistant``), each with the ``run`` number added;
    - ``run_finished``: ``stop_reason`` (the agent's, or ``stopped`` / ``error``),
      ``final_message``, ``turns``, ``tool_calls``, ``tool_errors``, ``seconds``;
    - ``scene_reset``.

    ``frames`` holds the latest camera image as JPEG bytes.
    """

    def __init__(
        self,
        *,
        host: str | None = None,
        chat_client_factory: Callable[[str], ChatClient] | None = None,
        camera: str = "angled",
        width: int = 800,
        height: int = 600,
        fps: int = 25,
        realtime: bool = True,
        max_turns: int = 30,
    ) -> None:
        _check_camera(camera)
        self.events = Feed(maxlen=2000)
        self.frames = Feed(maxlen=1)
        self._host = host
        self._chat_client_factory = chat_client_factory
        self._width, self._height = width, height
        self._fps = fps
        self._realtime = realtime
        self._max_turns = max_turns
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "status": "idle", "run": 0, "model": None, "instruction": None, "camera": camera,
        }  # fmt: skip
        self._thread: threading.Thread | None = None
        self._shutting_down = False  # set by shutdown(): stop rendering, let a motion finish fast
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._failure: BaseException | None = None
        # Owned by the simulation thread:
        self._env: ArmEnv | None = None
        self._renderer: mujoco.Renderer | None = None
        self._skills: RobotSkills | None = None
        self._live: LiveView | None = None
        self._task: asyncio.Task | None = None
        self._counts: dict[str, int] = {}
        self._closing: asyncio.Event | None = None

    # ------------------------------------------------------------------ lifecycle

    def start(self, timeout: float = 60) -> None:
        """Start the simulation thread; returns once the first frame exists."""
        self._thread = threading.Thread(target=self._thread_main, name="llm-arm-sim", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise RuntimeError(f"the simulation did not start within {timeout:g} s")
        if self._failure is not None:
            raise RuntimeError(f"cannot start the simulation: {self._failure}") from self._failure
        with self._lock:
            self._publish({"type": "state", **self._state})

    def shutdown(self) -> None:
        """Start closing, without waiting: cancel any run, let a motion under way finish at
        once rather than in real time, and end the readers of ``events`` and ``frames`` (the
        web page's streams)."""
        self._shutting_down = True
        if self._live is not None:
            self._live.realtime = False
        if self._loop is not None and self._closing is not None:
            with contextlib.suppress(RuntimeError):  # the loop has already finished
                self._loop.call_soon_threadsafe(self._closing.set)
        self.events.close()
        self.frames.close()

    def close(self, timeout: float = 10) -> None:
        """Shut down, and wait for the simulation thread to end."""
        if self._thread is None:
            return
        self.shutdown()
        self._thread.join(timeout)

    # ------------------------------------------------------------------ commands

    def _publish(self, event: dict[str, Any]) -> None:
        """Publish ``event`` with the wall-clock time, so the page can show how long a step
        took even when it replays the events after a reload."""
        self.events.publish({**event, "time": time.time()})

    def state(self) -> dict[str, Any]:
        """``status`` (idle, running, stopping), ``run`` (the latest run's number), its
        ``model`` and ``instruction``, and the ``camera`` shown."""
        with self._lock:
            return dict(self._state)

    def run(self, instruction: str, model: str) -> int:
        """Start the agent on ``instruction`` with ``model``; returns the run's number."""
        with self._lock:
            if self._state["status"] != "idle":
                raise SessionBusy("The arm is busy with another instruction. Stop it first.")
            run = self._state["run"] + 1
            self._call_soon(self._begin, run, instruction, model)
            self._state.update(status="running", run=run, model=model, instruction=instruction)
            self._publish(
                {"type": "run_started", "run": run, "model": model, "instruction": instruction}
            )
            self._publish({"type": "state", **self._state})
        return run

    def stop(self) -> bool:
        """Cancel the run: at once while the model thinks, after the current motion while the
        arm moves. False if nothing was running."""
        with self._lock:
            if self._state["status"] != "running":
                return False
            self._call_soon(self._cancel)
            self._state["status"] = "stopping"
            self._publish({"type": "state", **self._state})
        return True

    def reset(self) -> concurrent.futures.Future[None]:
        """Put the arm and the cubes back where they started."""
        done: concurrent.futures.Future[None] = concurrent.futures.Future()
        with self._lock:
            if self._state["status"] != "idle":
                raise SessionBusy("Stop the run before resetting the scene.")
            self._call_soon(self._reset, done)
        return done

    def set_camera(self, name: str) -> None:
        _check_camera(name)
        with self._lock:
            self._state["camera"] = name
            self._publish({"type": "state", **self._state})
        self._call_soon(self._capture)

    def _call_soon(self, callback: Callable[..., Any], *args: Any) -> None:
        if self._loop is None:
            raise RuntimeError("the simulation is not running")
        try:
            self._loop.call_soon_threadsafe(callback, *args)
        except RuntimeError as error:  # the loop has closed
            raise RuntimeError("the simulation is not running") from error

    # ------------------------------------------------------------------ simulation thread

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._main())
        except BaseException as error:
            if self._ready.is_set():
                traceback.print_exc()
            else:
                self._failure = error
                self._ready.set()

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._closing = asyncio.Event()
        self._env = ArmEnv()
        self._renderer = mujoco.Renderer(self._env.model, height=self._height, width=self._width)
        try:
            self._skills = RobotSkills(self._env)
            self._live = LiveView(self._env, self._capture, fps=self._fps)
            self._live.realtime = self._realtime
            self._capture()
            self._ready.set()
            await self._closing.wait()
            if self._task is not None:
                self._task.cancel()
                await asyncio.wait([self._task])
        finally:
            self._renderer.close()

    def _capture(self) -> None:
        if self._shutting_down:
            return
        self._renderer.update_scene(self._env.data, camera=self._state["camera"])
        self.frames.publish(encode_jpeg(self._renderer.render()))

    def _begin(self, run: int, instruction: str, model: str) -> None:
        self._counts = {"turns": 0, "tool_calls": 0, "tool_errors": 0}
        self._task = asyncio.create_task(self._episode(run, instruction, model))
        self._task.add_done_callback(functools.partial(self._finished, run, time.perf_counter()))

    async def _episode(self, run: int, instruction: str, model: str) -> Any:
        def on_event(event: Event) -> None:
            if event["type"] == "model_request":
                self._counts["turns"] = event["turn"]
            elif event["type"] == "tool_call":
                self._counts["tool_calls"] += 1
                self._counts["tool_errors"] += int(event["is_error"])
            self._publish({**event, "run": run})

        chat_client = self._chat_client_factory(model) if self._chat_client_factory else None
        async with Client(create_server(self._skills)) as client:
            agent = OllamaAgent(
                client,
                model=model,
                chat_client=chat_client,
                host=self._host,
                max_turns=self._max_turns,
                on_event=on_event,
            )
            return await agent.run(instruction)

    def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()

    def _finished(self, run: int, started: float, task: asyncio.Task) -> None:
        if task.cancelled():
            stop_reason, message = "stopped", ""
        elif (error := task.exception()) is not None:
            traceback.print_exception(error)
            stop_reason, message = "error", f"{type(error).__name__}: {error}"
        else:
            result = task.result()
            stop_reason, message = result.stop_reason, result.final_message
        self._task = None
        with self._lock:
            self._state["status"] = "idle"
            self._publish(
                {
                    "type": "run_finished",
                    "run": run,
                    "stop_reason": stop_reason,
                    "final_message": message,
                    **self._counts,
                    "seconds": round(time.perf_counter() - started, 1),
                }
            )
            self._publish({"type": "state", **self._state})

    def _reset(self, done: concurrent.futures.Future[None]) -> None:
        try:
            self._env.reset()
            self._live.resync()
            self._capture()
        except Exception as error:
            done.set_exception(error)
            return
        self._publish({"type": "scene_reset"})
        done.set_result(None)


def _check_camera(name: str) -> None:
    if name not in CAMERAS:
        raise ValueError(f"unknown camera {name!r}; the cameras are {', '.join(CAMERAS)}")
