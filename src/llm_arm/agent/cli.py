"""``llm-arm-agent``: have an Ollama model carry out one instruction with the simulated arm.

Starts the MCP server as a subprocess on stdio, runs the agent loop and prints each tool
call as it happens. Exit status 0 means the model gave a final answer.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import anyio
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from llm_arm.agent.agent import ChatClient, Event, OllamaAgent

_SHOWN = 240  # characters of a tool result printed when it has no message


def _summary(result: str) -> str:
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("message"), str):
        return data["message"]
    return result if len(result) <= _SHOWN else result[:_SHOWN] + " ..."


def _print_event(event: Event) -> None:
    if event["type"] == "tool_call":
        args = ", ".join(f"{key}={value!r}" for key, value in event["arguments"].items())
        print(f"[{event['turn']}] {event['name']}({args})")
        print(f"      {'ERROR: ' if event['is_error'] else ''}{_summary(event['result'])}")
    elif event["type"] == "assistant" and event["content"]:
        print(f"[{event['turn']}] model: {event['content']}")
    sys.stdout.flush()


async def _run(args: argparse.Namespace, chat_client: ChatClient | None) -> int:
    server_args = ["-m", "llm_arm.server"]
    if args.viewer:
        server_args.append("--viewer")
    if args.record:
        server_args += ["--record", str(Path(args.record).resolve())]
    params = StdioServerParameters(command=sys.executable, args=server_args)
    async with Client(params) as client:
        agent = OllamaAgent(
            client,
            model=args.model,
            chat_client=chat_client,
            host=args.host,
            max_turns=args.max_turns,
            on_event=_print_event,
        )
        result = await agent.run(args.instruction)
    if result.stop_reason == "max_turns":
        print(f"Stopped after {result.turns} model turns without a final answer.")
    elif result.stop_reason == "model_error":
        print(result.final_message)
    return 0 if result.stop_reason == "final_answer" else 1


def main(argv: Sequence[str] | None = None, *, chat_client: ChatClient | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-arm-agent",
        description="Have an Ollama model carry out an instruction with the simulated robot arm.",
    )
    parser.add_argument("instruction", help='what to do, e.g. "Put the red cube in the bin."')
    parser.add_argument("--model", required=True, help="an Ollama model with tool calling")
    parser.add_argument("--host", help="Ollama URL (default: $OLLAMA_HOST or localhost:11434)")
    parser.add_argument("--viewer", action="store_true", help="watch in the MuJoCo viewer")
    parser.add_argument("--record", metavar="PATH", help="record the episode to this MP4 file")
    parser.add_argument("--max-turns", type=int, default=30, help="model replies before giving up")
    args = parser.parse_args(argv)
    return anyio.run(_run, args, chat_client)
