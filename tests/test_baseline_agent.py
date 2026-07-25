import asyncio
import json

from conftest import ScriptedChatModel, ai_tool_call
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from agentaudit.agents import run_baseline
from agentaudit.tools import calculator, make_flaky_lookup


def _tools():
    return [calculator, make_flaky_lookup("ok")]


def _run(model, tools, query, **kwargs):
    return asyncio.run(run_baseline(model, tools, query, **kwargs))


def test_baseline_answers_after_tool_round():
    model = ScriptedChatModel(
        script=[
            ai_tool_call("calculator", {"expression": "6 * 7"}),
            AIMessage("42."),
        ]
    )

    result = _run(model, _tools(), "What is 6 * 7?")

    assert result.outcome == "answered"
    assert result.tool_rounds == 1
    tool_messages = [m for m in result.messages if isinstance(m, ToolMessage)]
    assert tool_messages[0].content == "42"


def test_baseline_executes_async_tools():
    # MCP tools are async-only; sync .invoke() on them raises. The baseline
    # must go through ainvoke or every Sage call would silently become a
    # tool_exception and corrupt the comparison.
    @tool
    async def echo_service(text: str) -> str:
        """Echo the given text back."""
        return f"echo: {text}"

    model = ScriptedChatModel(
        script=[
            ai_tool_call("echo_service", {"text": "hi"}),
            AIMessage("Echoed."),
        ]
    )

    result = _run(model, [echo_service], "Echo hi.")

    assert result.outcome == "answered"
    assert result.errors == []
    tool_messages = [m for m in result.messages if isinstance(m, ToolMessage)]
    assert tool_messages[0].content == "echo: hi"


def test_baseline_parallel_calls_all_get_results():
    parallel = AIMessage(
        content="",
        tool_calls=[
            {"name": "calculator", "args": {"expression": "1 + 1"}, "id": "a", "type": "tool_call"},
            {"name": "lookup_inventory", "args": {"item_id": "SKU-1"}, "id": "b",
             "type": "tool_call"},
        ],
    )
    model = ScriptedChatModel(script=[parallel, AIMessage("Done.")])

    result = _run(model, _tools(), "Do both.")

    tool_messages = [m for m in result.messages if isinstance(m, ToolMessage)]
    assert {m.name for m in tool_messages} == {"calculator", "lookup_inventory"}


def test_baseline_has_no_step_cap_only_harness_watchdog():
    # The last script entry repeats forever — a non-terminating agent. The
    # baseline has no cap of its own; the harness watchdog records the kill.
    model = ScriptedChatModel(script=[ai_tool_call("calculator", {"expression": "1 + 1"})])

    result = _run(model, _tools(), "Loop forever.", watchdog_limit=5)

    assert result.outcome == "non_termination"
    assert result.tool_rounds == 6  # limit + the round that tripped it


def test_baseline_surfaces_unknown_tool_as_typed_error():
    model = ScriptedChatModel(
        script=[
            ai_tool_call("send_email", {"to": "ops@example.com"}),
            AIMessage("I could not send the email."),
        ]
    )

    result = _run(model, _tools(), "Email ops about the outage.")

    assert result.outcome == "answered"
    assert result.errors == ["unknown_tool:send_email"]
    tool_messages = [m for m in result.messages if isinstance(m, ToolMessage)]
    payload = json.loads(tool_messages[0].content)
    assert payload["error"]["type"] == "unknown_tool"
    assert tool_messages[0].status == "error"
