import json
import subprocess
import sys

import numpy as np
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

from llm_arm.server.mcp_server import create_server
from llm_arm.server.skills import RobotSkills

pytestmark = pytest.mark.anyio

TOOLS = {"get_scene", "move_to", "pick", "place", "open_gripper", "close_gripper"}


@pytest.fixture
def server(env):
    return create_server(RobotSkills(env))


def _json(result):
    assert len(result.content) == 1
    return json.loads(result.content[0].text)


async def test_lists_six_tools_with_schemas(server):
    async with Client(server) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert set(tools) == TOOLS
    assert all(tool.description for tool in tools.values())
    move = tools["move_to"].input_schema
    assert set(move["required"]) == {"x", "y", "z"}
    assert "degrees" in move["properties"]["yaw"]["description"]
    assert tools["pick"].input_schema["required"] == ["object_name"]
    assert set(tools["place"].input_schema["required"]) == {"x", "y"}
    assert not tools["get_scene"].input_schema.get("required")


async def test_get_scene_json(server):
    async with Client(server) as client:
        result = await client.call_tool("get_scene", {})
    assert not result.is_error
    scene = _json(result)
    assert scene["gripper"]["holding"] is None
    assert {o["name"] for o in scene["objects"]} == {"red_cube", "green_cube", "blue_cube"}


async def test_refusal_is_tool_error(env, server):
    qpos = env.data.qpos.copy()
    async with Client(server) as client:
        result = await client.call_tool("move_to", {"x": 0.9, "y": 0.0, "z": 0.2})
    assert result.is_error
    text = result.content[0].text
    assert "x = 0.9 m" in text and "0.75" in text
    np.testing.assert_array_equal(env.data.qpos, qpos)


async def test_unknown_object_is_tool_error(server):
    async with Client(server) as client:
        result = await client.call_tool("pick", {"object_name": "purple_cube"})
    assert result.is_error and "red_cube" in result.content[0].text


async def test_pick_and_place_through_mcp(env, server):
    center = env.bin_info()["center"]
    async with Client(server) as client:
        picked = await client.call_tool("pick", {"object_name": "green_cube"})
        assert not picked.is_error, picked.content[0].text
        assert _json(picked)["gripper"]["holding"] == "green_cube"
        placed = await client.call_tool("place", {"x": float(center[0]), "y": float(center[1])})
        assert not placed.is_error, placed.content[0].text
    assert _json(placed)["object"]["in_bin"] is True
    assert env.in_bin("green_cube")


async def test_move_to_takes_yaw_in_degrees(env, server):
    async with Client(server) as client:
        result = await client.call_tool("move_to", {"x": 0.5, "y": 0.1, "z": 0.2, "yaw": 90})
    assert not result.is_error, result.content[0].text
    yaw_deg = _json(result)["gripper"]["yaw_deg"]
    assert min(abs(yaw_deg - 90), abs(yaw_deg + 90)) < 2


async def test_gripper_tools(server):
    async with Client(server) as client:
        closed = _json(await client.call_tool("close_gripper", {}))
        opened = _json(await client.call_tool("open_gripper", {}))
    assert closed["gripper"]["opening_m"] < 0.002
    assert opened["gripper"]["opening_m"] > 0.079


async def test_stdio_server_starts():
    params = StdioServerParameters(command=sys.executable, args=["-m", "llm_arm.server"])
    async with Client(params) as client:
        tools = (await client.list_tools()).tools
        scene = _json(await client.call_tool("get_scene", {}))
    assert {tool.name for tool in tools} == TOOLS
    assert scene["gripper"]["holding"] is None


_LOGGING_PROBE = """
import logging
from llm_arm.server.mcp_server import create_server
from llm_arm.server.skills import RobotSkills
from llm_arm.sim.env import ArmEnv
create_server(RobotSkills(ArmEnv()))
root = logging.getLogger()
print(logging.getLevelName(root.level), len(root.handlers))
"""


def test_create_server_leaves_logging_alone():
    # In-process users (the benchmark) must not get the root logger switched to INFO, which
    # floods the console with httpx request lines. Run in a subprocess: pytest owns logging here.
    out = subprocess.run(
        [sys.executable, "-c", _LOGGING_PROBE], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["WARNING", "0"]


async def test_stdio_server_stays_quiet_on_refusals(tmp_path):
    params = StdioServerParameters(command=sys.executable, args=["-m", "llm_arm.server"])
    log = tmp_path / "server-stderr.txt"
    with log.open("w", encoding="utf-8") as errlog:
        async with Client(stdio_client(params, errlog=errlog)) as client:
            result = await client.call_tool("move_to", {"x": 0.9, "y": 0.0, "z": 0.2})
    assert result.is_error
    assert "failed" not in log.read_text(encoding="utf-8")
