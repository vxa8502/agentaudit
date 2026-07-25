"""Plain ReAct-loop baseline — same tools, no step cap, no abstain branch.

Exists as a working comparison for the guarded graph. The loop itself has
no cap; the *runner* applies a watchdog so the eval harness can record
non-termination as a failure category without running forever — the agent
is unguarded, the harness is not.

Async throughout: MCP tools are async-only, and parallel tool calls
execute concurrently, matching the guarded graph's ToolNode so neither
execution mode nor error formatting differs between the two agents.
"""

import asyncio
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from agentaudit.errors import format_tool_exception, typed_tool_error
from agentaudit.outcomes import ANSWERED, NON_TERMINATION

DEFAULT_WATCHDOG_LIMIT = 25


@dataclass
class BaselineResult:
    messages: list[AnyMessage]
    outcome: str  # ANSWERED | NON_TERMINATION
    tool_rounds: int = 0
    errors: list[str] = field(default_factory=list)


async def _execute_tool_call(
    tools_by_name: dict[str, BaseTool], tool_call: dict, errors: list[str]
) -> ToolMessage:
    tool_ = tools_by_name.get(tool_call["name"])
    if tool_ is None:
        errors.append(f"unknown_tool:{tool_call['name']}")
        return ToolMessage(
            content=typed_tool_error("unknown_tool", f"no tool named {tool_call['name']!r}"),
            tool_call_id=tool_call["id"],
            name=tool_call["name"],
            status="error",
        )
    try:
        content = str(await tool_.ainvoke(tool_call["args"]))
    except Exception as exc:  # noqa: BLE001 — surfaced to the model, logged for the harness
        errors.append(f"tool_exception:{tool_call['name']}")
        return ToolMessage(
            content=format_tool_exception(exc),
            tool_call_id=tool_call["id"],
            name=tool_call["name"],
            status="error",
        )
    return ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_call["name"])


async def run_baseline(
    model: BaseChatModel,
    tools: list[BaseTool],
    query: str,
    *,
    watchdog_limit: int = DEFAULT_WATCHDOG_LIMIT,
) -> BaselineResult:
    bound = model.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}
    messages: list[AnyMessage] = [HumanMessage(query)]
    tool_rounds = 0
    errors: list[str] = []

    while True:
        response = await bound.ainvoke(messages)
        messages.append(response)
        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            return BaselineResult(messages, ANSWERED, tool_rounds, errors)

        tool_rounds += 1
        if tool_rounds > watchdog_limit:
            return BaselineResult(messages, NON_TERMINATION, tool_rounds, errors)

        results = await asyncio.gather(
            *(_execute_tool_call(tools_by_name, tc, errors) for tc in tool_calls)
        )
        messages.extend(results)
