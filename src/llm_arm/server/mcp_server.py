"""The MCP server: six robot tools over `RobotSkills`, served on stdio.

Run it with ``llm-arm-server`` or ``python -m llm_arm.server``. Every tool is
``async`` so the simulation (and OpenGL, when recording) stays on one thread;
a refused or failed action comes back as a tool error whose text says why.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.logging import configure_logging
from pydantic import Field

from llm_arm.server.skills import RobotSkills, SkillError
from llm_arm.sim.env import ArmEnv

INSTRUCTIONS = (
    "You control a simulated Franka Panda robot arm above a table. On the table are three "
    "4 cm cubes (red_cube, green_cube, blue_cube) and an open bin. Positions are in metres: "
    "x points forward from the robot base, y to the robot's left, z up from the table top. "
    "The gripper always points straight down; yaw is its turn about the vertical axis, in "
    "degrees. Call get_scene to see where everything is. pick and place carry out whole "
    "pick-and-place motions; move_to, open_gripper and close_gripper give finer control. A "
    "move outside the workspace or beyond a joint's range is refused with an error naming "
    "the limit, and then the robot has not moved."
)

Metres = Annotated[float, Field(description="metres")]


def create_server(skills: RobotSkills) -> MCPServer:
    """An MCP server whose tools act on ``skills`` (and through it, on one simulation)."""
    # log_level=None: leave logging to whoever runs the server (main() for stdio). MCPServer
    # would otherwise set the root logger to INFO in-process.
    server = MCPServer("llm-arm", instructions=INSTRUCTIONS, log_level=None)

    @server.tool()
    async def get_scene() -> dict[str, Any]:
        """Describe the scene as JSON.

        Returns the gripper (fingertip-centre position, yaw in degrees, opening, the object it
        holds), every cube (name, colour, centre position, yaw, what it rests on, whether it
        is in the bin), the bin, the workspace limits and the safe travel height.
        """
        return _call(skills.scene)

    @server.tool()
    async def move_to(
        x: Annotated[float, Field(description="Target x in metres (forward from the robot base).")],
        y: Annotated[
            float, Field(description="Target y in metres (positive is the robot's left).")
        ],
        z: Annotated[float, Field(description="Target height in metres above the table top.")],
        yaw: Annotated[
            float | None,
            Field(
                description="Gripper yaw in degrees about the vertical axis: 0 = fingers close "
                "along y, 90 = along x. Leave out to keep the current yaw."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Move the gripper in a straight line so its fingertip centre ends at (x, y, z).

        The gripper keeps pointing down, and a held cube moves with it. Refused, without moving,
        if the target is outside the workspace or the arm cannot reach it.
        """
        radians = None if yaw is None else math.radians(yaw)
        return _call(lambda: skills.move_to(x, y, z, radians))

    @server.tool()
    async def pick(
        object_name: Annotated[
            str, Field(description="The cube to pick up: red_cube, green_cube or blue_cube.")
        ],
    ) -> dict[str, Any]:
        """Pick up a cube.

        The gripper rises to the safe height, moves above the cube, turns to match it, opens,
        descends, grips it and lifts it back to the safe height. Fails if already holding one.
        """
        return _call(lambda: skills.pick(object_name))

    @server.tool()
    async def place(
        x: Annotated[float, Field(description="Where to put the held cube: x in metres.")],
        y: Annotated[float, Field(description="Where to put the held cube: y in metres.")],
        yaw: Annotated[
            float | None,
            Field(description="Cube yaw in degrees when it is put down. Leave out to keep it."),
        ] = None,
    ) -> dict[str, Any]:
        """Put the held cube down at (x, y).

        The gripper carries it there at the safe height, lowers it onto whatever is below (the
        table, the bin floor or another cube, so placing on a cube stacks it), lets go and rises.
        Returns where the cube ended up.
        """
        radians = None if yaw is None else math.radians(yaw)
        return _call(lambda: skills.place(x, y, radians))

    @server.tool()
    async def open_gripper() -> dict[str, Any]:
        """Open the fingers. A held cube is dropped where it is."""
        return _call(skills.open_gripper)

    @server.tool()
    async def close_gripper() -> dict[str, Any]:
        """Close the fingers without moving the arm. To pick a cube up, use pick."""
        return _call(skills.close_gripper)

    return server


def _call(action: Callable[[], dict]) -> dict:
    try:
        return action()
    except SkillError as error:
        raise ToolError(str(error)) from error
    except Exception as error:  # the model sees the cause instead of a bare failure
        raise ToolError(f"Internal error ({type(error).__name__}): {error}") from error


def _attach_viewer(env: ArmEnv) -> Callable[[], None]:
    """Show the simulation in MuJoCo's viewer, paced to real time. Returns a closer."""
    import mujoco.viewer  # noqa: PLC0415 - only needed with --viewer

    handle = mujoco.viewer.launch_passive(env.model, env.data)
    every = max(1, round(1 / 60 / env.model.opt.timestep))
    state = {"offset": time.perf_counter() - env.time, "steps": 0}

    def on_step(e: ArmEnv) -> None:
        state["steps"] += 1
        if state["steps"] % every or not handle.is_running():
            return
        now = time.perf_counter()
        due = e.time + state["offset"]
        if due > now:
            time.sleep(due - now)
        elif now - due > 0.1:  # the sim sat idle waiting for a tool call: catch up at once
            state["offset"] = now - e.time
        handle.sync()

    env.add_step_callback(on_step)
    return handle.close


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-arm-server", description="Serve the simulated robot arm over MCP (stdio)."
    )
    parser.add_argument("--viewer", action="store_true", help="show the MuJoCo viewer, real time")
    parser.add_argument("--record", metavar="PATH", help="record the session to this MP4 file")
    parser.add_argument("--camera", default="angled", help="camera to record: angled, front, top")
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="stderr logging; INFO also logs every refused call (default: WARNING)",
    )
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    env = ArmEnv()
    closers: list[Callable[[], object]] = []
    if args.record:
        from llm_arm.sim.recorder import VideoRecorder  # noqa: PLC0415 - needs OpenGL

        closers.append(VideoRecorder(env, args.record, camera=args.camera).close)
    if args.viewer:
        closers.append(_attach_viewer(env))
    try:
        create_server(RobotSkills(env)).run("stdio")
    finally:
        for close in reversed(closers):
            close()
    return 0
