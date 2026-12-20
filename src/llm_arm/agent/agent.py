"""The agent loop: an Ollama chat model calls the robot's MCP tools until it answers in text.

Each turn sends the conversation and the tool list to the model. Tool calls in the
reply run in order through the MCP client, and their results (errors included) go
back to the model as ``tool`` messages. A reply without tool calls ends the episode.
Malformed calls (an unknown tool, arguments that are not a JSON object) are answered
with an error message instead of stopping the loop.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import ollama
from mcp import Client

SYSTEM_PROMPT = """\
You control a simulated robot arm with a two-finger gripper by calling tools.
On the table there are three 4 cm cubes (red_cube, green_cube, blue_cube) and an open bin.

- Call get_scene first: it gives every position. Positions are in metres: x forward from \
the robot, y to the robot's left, z up; the table top is z = 0.
- To move a cube, call pick with its name, then place with the x and y where it should go. \
place lowers the cube onto whatever is below, so placing at another cube's x and y stacks it \
there, and placing at the bin's center puts it in the bin.
- A tool error says which limit was hit or what went wrong. Fix the call and try again.
- When the task is done, answer with one short sentence and call no more tools."""

StopReason = Literal["final_answer", "max_turns", "model_error"]
Event = dict[str, Any]


class ChatClient(Protocol):
    """The part of ``ollama.AsyncClient`` the agent uses."""

    async def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        options: Mapping[str, Any] | None = None,
    ) -> ollama.ChatResponse: ...


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    result: str  # the text the model got back
    is_error: bool


@dataclass
class AgentResult:
    final_message: str
    tool_calls: list[ToolCallRecord]
    turns: int  # model replies requested
    stop_reason: StopReason
    messages: list[dict[str, Any]]  # the whole conversation, as sent to the model


def _property(schema: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON-schema property cut down to what Ollama keeps: type, description, enum, items.

    An optional MCP argument arrives as ``anyOf: [{type: X}, {type: null}]``, which Ollama
    would drop entirely; it becomes plain type X (optional because it is not required).
    """
    options = schema.get("anyOf") or schema.get("oneOf")
    if options:
        non_null = [o for o in options if o.get("type") != "null"]
        if len(non_null) == 1:
            schema = {**schema, **non_null[0]}
    out: dict[str, Any] = {}
    for key in ("type", "description", "enum"):
        if key in schema:
            out[key] = schema[key]
    if "items" in schema:
        out["items"] = _property(schema["items"])
    return out


def mcp_tools_to_ollama(tools: Sequence[Any]) -> list[dict[str, Any]]:
    """MCP tool definitions as Ollama ``tools`` entries."""
    converted = []
    for tool in tools:
        schema = tool.input_schema or {}
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": " ".join((tool.description or "").split()),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            name: _property(prop)
                            for name, prop in (schema.get("properties") or {}).items()
                        },
                        "required": list(schema.get("required") or []),
                    },
                },
            }
        )
    return converted


def _parse_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    """Tool-call arguments as a dict, or an explanation for the model of what is wrong."""
    if raw is None:
        return {}, None
    if isinstance(raw, Mapping):
        return dict(raw), None
    if isinstance(raw, str):
        if not raw.strip():
            return {}, None
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return {}, f"The arguments are not valid JSON: {raw!r}. Send a JSON object."
        if isinstance(value, dict):
            return value, None
    return {}, f"The arguments must be a JSON object, not {raw!r}."


def _result_text(result: Any) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")


class OllamaAgent:
    """Runs one instruction to completion with an Ollama model and an MCP client.

    ``on_event`` hears about progress as it happens: ``model_request`` before each model
    call, ``tool_start`` before each tool call (malformed ones included), ``tool_call``
    once that call has its result, and ``assistant`` for the model's text.
    """

    def __init__(
        self,
        mcp_client: Client,
        *,
        model: str,
        chat_client: ChatClient | None = None,
        host: str | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        max_turns: int = 30,
        temperature: float = 0.0,
        num_ctx: int = 16384,
        on_event: Callable[[Event], None] | None = None,
    ) -> None:
        self.mcp = mcp_client
        self.model = model
        self.chat_client: ChatClient = chat_client or ollama.AsyncClient(host=host)
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        # num_ctx: Ollama's default context is small and it truncates silently.
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        self.on_event = on_event

    async def run(self, instruction: str) -> AgentResult:
        tools = mcp_tools_to_ollama((await self.mcp.list_tools()).tools)
        names = [tool["function"]["name"] for tool in tools]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": instruction},
        ]
        records: list[ToolCallRecord] = []
        for turn in range(1, self.max_turns + 1):
            self._emit({"type": "model_request", "turn": turn})
            try:
                response = await self.chat_client.chat(
                    model=self.model, messages=messages, tools=tools, options=self.options
                )
            except Exception as error:  # Ollama down, model missing, bad response: stop here
                return AgentResult(f"Model error: {error}", records, turn, "model_error", messages)
            reply = response.message
            text = (reply.content or "").strip()
            calls = [
                (call.function.name, *_parse_arguments(call.function.arguments))
                for call in reply.tool_calls or []
            ]
            entry: dict[str, Any] = {"role": "assistant", "content": reply.content or ""}
            if calls:  # parsed arguments only: Ollama rejects a history with string arguments
                entry["tool_calls"] = [
                    {"function": {"name": name, "arguments": args}} for name, args, _ in calls
                ]
            messages.append(entry)
            if text or not calls:
                self._emit({"type": "assistant", "turn": turn, "content": text})
            if not calls:
                return AgentResult(text, records, turn, "final_answer", messages)
            for name, arguments, problem in calls:
                self._emit(
                    {"type": "tool_start", "turn": turn, "name": name, "arguments": arguments}
                )
                if name not in names:
                    result, is_error = (
                        f"Unknown tool {name!r}. The tools are: {', '.join(names)}.",
                        True,
                    )
                elif problem is not None:
                    result, is_error = problem, True
                else:
                    outcome = await self.mcp.call_tool(name, arguments)
                    result, is_error = _result_text(outcome), bool(outcome.is_error)
                records.append(ToolCallRecord(name, arguments, result, is_error))
                messages.append({"role": "tool", "tool_name": name, "content": result})
                self._emit(
                    {
                        "type": "tool_call",
                        "turn": turn,
                        "name": name,
                        "arguments": arguments,
                        "result": result,
                        "is_error": is_error,
                    }
                )
        return AgentResult("", records, self.max_turns, "max_turns", messages)

    def _emit(self, event: Event) -> None:
        if self.on_event is not None:
            self.on_event(event)
