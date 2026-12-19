"""A stand-in for a model that plays a task's scripted solution through the agent loop."""

from __future__ import annotations

import json
from collections.abc import Generator, Mapping, Sequence
from typing import Any

from ollama import ChatResponse, Message

from llm_arm.benchmark.tasks import Task, ToolCall

ORACLE = "oracle"


def _reply(*, call: ToolCall | None = None, text: str = "") -> ChatResponse:
    calls = None
    if call is not None:
        name, arguments = call
        calls = [
            Message.ToolCall(function=Message.ToolCall.Function(name=name, arguments=arguments))
        ]
    message = Message(role="assistant", content=text, tool_calls=calls)
    return ChatResponse(model=ORACLE, message=message, done=True)


class OracleChatClient:
    """Implements ``ChatClient``: calls ``get_scene``, then the task's oracle, one call per turn.

    Each tool result is sent back into the oracle generator; when it finishes, the reply is a
    final answer.
    """

    def __init__(self, task: Task) -> None:
        self.task = task
        self._plan: Generator[ToolCall, str, None] | None = None

    async def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        options: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        last = messages[-1]
        if self._plan is None:
            if last.get("role") != "tool" or last.get("tool_name") != "get_scene":
                return _reply(call=("get_scene", {}))
            self._plan = self.task.oracle(json.loads(last["content"]))
            step = next(self._plan, None)
        else:
            try:
                step = self._plan.send(last["content"])
            except StopIteration:
                step = None
        if step is None:
            return _reply(text="Done.")
        return _reply(call=step)
