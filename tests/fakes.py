"""A stand-in for Ollama's chat client that plays a fixed script."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from ollama import ChatResponse, Message

ToolCalls = Sequence[tuple[str, Any]]  # (tool name, arguments: a dict, or a raw string)
Step = ToolCalls | str | BaseException


class ScriptedChat:
    """Answers the n-th chat request with the n-th step of the script.

    A step is a list of tool calls, a final answer (a string), or an exception to raise.
    With ``repeat_last`` the last step repeats forever. Every request is kept in ``calls``.
    """

    def __init__(self, steps: Sequence[Step], *, repeat_last: bool = False) -> None:
        self.steps = list(steps)
        self.repeat_last = repeat_last
        self.calls: list[dict[str, Any]] = []

    async def chat(self, *, model, messages, tools, options=None) -> ChatResponse:
        self.calls.append(
            {
                "model": model,
                "messages": copy.deepcopy(list(messages)),
                "tools": tools,
                "options": options,
            }
        )
        index = len(self.calls) - 1
        if index >= len(self.steps):
            if not self.repeat_last:
                raise AssertionError(f"the script has only {len(self.steps)} steps")
            index = len(self.steps) - 1
        step = self.steps[index]
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, str):
            message = Message(role="assistant", content=step)
        else:
            calls = [
                # model_construct skips validation, so arguments may be a raw string as some
                # models send them.
                Message.ToolCall.model_construct(
                    function=Message.ToolCall.Function.model_construct(name=name, arguments=args)
                )
                for name, args in step
            ]
            message = Message.model_construct(role="assistant", content="", tool_calls=calls)
        return ChatResponse.model_construct(model=model, message=message, done=True)
