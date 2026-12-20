import json
import os

import ollama
import pytest
from fakes import ScriptedChat
from mcp import Client

from llm_arm.agent import cli
from llm_arm.agent.agent import SYSTEM_PROMPT, OllamaAgent, mcp_tools_to_ollama
from llm_arm.server.mcp_server import create_server
from llm_arm.server.skills import RobotSkills

pytestmark = pytest.mark.anyio


@pytest.fixture
def server(env):
    return create_server(RobotSkills(env))


async def _run(server, chat, instruction="Put the red cube in the bin.", **kwargs):
    async with Client(server) as client:
        return await OllamaAgent(client, model="fake", chat_client=chat, **kwargs).run(instruction)


def _last_tool_message(chat):
    return chat.calls[-1]["messages"][-1]


async def test_tool_schema_conversion(server):
    async with Client(server) as client:
        tools = mcp_tools_to_ollama((await client.list_tools()).tools)
    assert {t["function"]["name"] for t in tools} == {
        "get_scene", "move_to", "pick", "place", "open_gripper", "close_gripper",
    }  # fmt: skip
    move = next(t for t in tools if t["function"]["name"] == "move_to")
    assert move["type"] == "function" and move["function"]["description"]
    params = move["function"]["parameters"]
    assert params["type"] == "object" and params["required"] == ["x", "y", "z"]
    assert params["properties"]["x"]["type"] == "number"
    yaw = params["properties"]["yaw"]
    assert yaw["type"] == "number" and "degrees" in yaw["description"] and "anyOf" not in yaw
    # Ollama's own Tool model drops what it doesn't know; the yaw type must survive it.
    parsed = ollama.Tool.model_validate(move)
    assert parsed.function.parameters.properties["yaw"].type == "number"
    scene = next(t for t in tools if t["function"]["name"] == "get_scene")
    assert scene["function"]["parameters"] == {"type": "object", "properties": {}, "required": []}


async def test_scripted_episode_puts_red_cube_in_bin(env, server):
    chat = ScriptedChat(
        [
            [("get_scene", {})],
            [("pick", {"object_name": "red_cube"})],
            [("place", {"x": 0.45, "y": -0.32})],
            "The red cube is in the bin.",
        ]
    )
    result = await _run(server, chat)
    assert result.stop_reason == "final_answer"
    assert result.final_message == "The red cube is in the bin."
    assert result.turns == 4
    assert [c.name for c in result.tool_calls] == ["get_scene", "pick", "place"]
    assert not any(c.is_error for c in result.tool_calls)
    assert env.in_bin("red_cube")
    first = chat.calls[0]["messages"]
    assert first[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert first[1] == {"role": "user", "content": "Put the red cube in the bin."}
    scene_reply = chat.calls[1]["messages"][-1]
    assert scene_reply["role"] == "tool" and scene_reply["tool_name"] == "get_scene"
    assert json.loads(scene_reply["content"])["gripper"]["holding"] is None
    assert chat.calls[0]["options"] == {"temperature": 0.0, "num_ctx": 16384}


async def test_tool_errors_are_fed_back(env, server):
    chat = ScriptedChat([[("move_to", {"x": 0.9, "y": 0.0, "z": 0.2})], "I could not reach it."])
    result = await _run(server, chat)
    assert result.tool_calls[0].is_error
    reply = _last_tool_message(chat)
    assert reply["role"] == "tool" and "x = 0.9 m" in reply["content"]
    assert result.stop_reason == "final_answer"


async def test_wrong_argument_types_are_fed_back(server):
    chat = ScriptedChat([[("move_to", {"x": "far", "y": 0, "z": 0.2})], "ok"])
    result = await _run(server, chat)
    assert result.tool_calls[0].is_error
    assert "x" in _last_tool_message(chat)["content"]


async def test_unknown_tool_is_reported(server):
    chat = ScriptedChat([[("fly_to", {"x": 1})], [("get_scene", {})], "done"])
    result = await _run(server, chat)
    unknown = result.tool_calls[0]
    assert unknown.is_error and "Unknown tool 'fly_to'" in unknown.result
    assert "pick" in unknown.result  # lists the real tools
    assert not result.tool_calls[1].is_error
    assert result.stop_reason == "final_answer"


async def test_string_arguments_are_parsed(env, server):
    chat = ScriptedChat(
        [[("pick", '{"object_name": "blue_cube"}')], [("place", "{not json")], "done"]
    )
    result = await _run(server, chat)
    assert not result.tool_calls[0].is_error
    assert result.tool_calls[0].arguments == {"object_name": "blue_cube"}
    assert env.held_object() == "blue_cube"
    bad = result.tool_calls[1]
    assert bad.is_error and "not valid JSON" in bad.result
    # The history sent back to the model holds parsed (dict) arguments only.
    for message in chat.calls[-1]["messages"]:
        for call in message.get("tool_calls", []):
            assert isinstance(call["function"]["arguments"], dict)


async def test_several_calls_in_one_turn_run_in_order(env, server):
    chat = ScriptedChat(
        [[("pick", {"object_name": "green_cube"}), ("place", {"x": 0.45, "y": -0.32})], "done"]
    )
    result = await _run(server, chat)
    assert [c.name for c in result.tool_calls] == ["pick", "place"]
    assert result.turns == 2 and env.in_bin("green_cube")


async def test_max_turns_stops(server):
    chat = ScriptedChat([[("get_scene", {})]], repeat_last=True)
    result = await _run(server, chat, max_turns=3)
    assert result.stop_reason == "max_turns"
    assert result.turns == 3 and len(result.tool_calls) == 3


async def test_model_error_stops_cleanly(server):
    chat = ScriptedChat([ollama.ResponseError("model 'nope' not found", 404)])
    result = await _run(server, chat)
    assert result.stop_reason == "model_error"
    assert "not found" in result.final_message
    assert result.tool_calls == []


async def test_events_are_reported(server):
    events = []
    chat = ScriptedChat([[("get_scene", {})], "done"])
    await _run(server, chat, on_event=events.append)
    assert [e["type"] for e in events] == [
        "model_request", "tool_start", "tool_call", "model_request", "assistant",
    ]  # fmt: skip
    assert [e["turn"] for e in events] == [1, 1, 1, 2, 2]
    start, call = events[1], events[2]
    assert (start["name"], start["arguments"]) == (call["name"], call["arguments"]) == (
        "get_scene", {},
    )  # fmt: skip
    assert events[4]["content"] == "done"


async def test_malformed_calls_are_announced_too(server):
    events = []
    chat = ScriptedChat([[("teleport", {}), ("pick", "not json")], "done"])
    await _run(server, chat, on_event=events.append)
    starts = [e["name"] for e in events if e["type"] == "tool_start"]
    calls = [(e["name"], e["is_error"]) for e in events if e["type"] == "tool_call"]
    assert starts == ["teleport", "pick"]
    assert calls == [("teleport", True), ("pick", True)]


def test_cli_prints_only_calls_and_answers(capsys):
    cli._print_event({"type": "model_request", "turn": 1})
    cli._print_event({"type": "tool_start", "turn": 1, "name": "get_scene", "arguments": {}})
    assert capsys.readouterr().out == ""
    cli._print_event({"type": "assistant", "turn": 2, "content": "Done."})
    assert capsys.readouterr().out == "[2] model: Done.\n"


@pytest.mark.slow
def test_cli_over_stdio(capsys):
    chat = ScriptedChat(
        [[("pick", {"object_name": "red_cube"})], [("place", {"x": 0.45, "y": -0.32})], "Done."]
    )
    code = cli.main(["Put the red cube in the bin.", "--model", "fake"], chat_client=chat)
    out = capsys.readouterr().out
    assert code == 0
    assert "pick(object_name='red_cube')" in out
    assert "Placed red_cube; it is in the bin" in out
    assert out.rstrip().endswith("Done.")


@pytest.mark.skipif(
    not os.environ.get("LLM_ARM_OLLAMA_MODEL"), reason="LLM_ARM_OLLAMA_MODEL not set"
)
async def test_live_ollama(server):
    async with Client(server) as client:
        agent = OllamaAgent(client, model=os.environ["LLM_ARM_OLLAMA_MODEL"], max_turns=12)
        result = await agent.run("Pick up the red cube and put it in the bin.")
    assert result.stop_reason in ("final_answer", "max_turns")
    assert result.tool_calls
