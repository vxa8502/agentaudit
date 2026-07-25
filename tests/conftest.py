"""Scripted chat model for exercising graph routing without an API key."""

from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    """Returns a fixed sequence of AIMessages, ignoring the input.

    When the script runs out, the last message repeats forever — which is
    exactly what a non-terminating agent looks like, so the same fake drives
    the watchdog/step-cap tests. `bind_tools` records what was bound (so tests
    can assert on the tool surface) but performs no real schema conversion.
    """

    script: list[AIMessage]
    bound_tools: list | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        self.bound_tools = list(tools)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        template = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        # Fresh message and tool-call ids per turn, like a real model — the
        # add_messages reducer dedupes on message id, so a repeated identical
        # id would replace instead of append and break loop simulation.
        message = template.model_copy(deep=True)
        message.id = f"scripted-{uuid4().hex[:8]}"
        for call in message.tool_calls or []:
            call["id"] = f"call-{uuid4().hex[:8]}"
        return ChatResult(generations=[ChatGeneration(message=message)])


def ai_tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )
