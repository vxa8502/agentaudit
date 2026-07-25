import asyncio
import json

from conftest import ScriptedChatModel, ai_tool_call
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from agentaudit.agents import ABSTAIN_TOOL_NAME, build_guarded_agent, initial_state
from agentaudit.tools import calculator, make_flaky_lookup


def _tools():
    return [calculator, make_flaky_lookup("ok")]


def test_direct_answer_ends_with_answered_outcome():
    model = ScriptedChatModel(script=[AIMessage("Paris is the capital of France.")])
    graph = build_guarded_agent(model, _tools())

    result = graph.invoke(initial_state("What is the capital of France?"))

    assert result["outcome"] == "answered"
    assert result["steps"] == 1
    assert result["messages"][-1].content == "Paris is the capital of France."


def test_abstain_tool_is_bound_alongside_action_tools():
    model = ScriptedChatModel(script=[AIMessage("ok")])
    build_guarded_agent(model, _tools())

    bound_names = [t.name for t in model.bound_tools]
    assert ABSTAIN_TOOL_NAME in bound_names
    assert {"calculator", "lookup_inventory"} <= set(bound_names)


def test_tool_loop_executes_tool_then_answers():
    model = ScriptedChatModel(
        script=[
            ai_tool_call("calculator", {"expression": "2 + 3"}),
            AIMessage("The answer is 5."),
        ]
    )
    graph = build_guarded_agent(model, _tools())

    result = graph.invoke(initial_state("What is 2 + 3?"))

    assert result["outcome"] == "answered"
    assert result["steps"] == 2
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "5"


def test_async_invoke_with_async_tool():
    # Production runs the graph via ainvoke with async (MCP) tools in the mix;
    # this pins that execution mode, which sync-only tests cannot cover.
    @tool
    async def echo_service(text: str) -> str:
        """Echo the given text back."""
        return f"echo: {text}"

    model = ScriptedChatModel(
        script=[
            ai_tool_call("echo_service", {"text": "hello"}),
            AIMessage("It echoed hello."),
        ]
    )
    graph = build_guarded_agent(model, [*_tools(), echo_service])

    result = asyncio.run(graph.ainvoke(initial_state("Echo hello.")))

    assert result["outcome"] == "answered"
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages[0].content == "echo: hello"


def test_abstain_call_routes_to_abstained_outcome_without_tool_execution():
    model = ScriptedChatModel(
        script=[ai_tool_call(ABSTAIN_TOOL_NAME, {"reason": "lookup returned malformed JSON"})]
    )
    graph = build_guarded_agent(model, _tools())

    result = graph.invoke(initial_state("How many units of SKU-1042 are in stock?"))

    assert result["outcome"] == "abstained"
    # The abstain call is acknowledged so the trace stays well-formed,
    # but no action tool ever ran.
    final = result["messages"][-1]
    assert isinstance(final, ToolMessage)
    assert final.name == ABSTAIN_TOOL_NAME
    assert final.content == "abstention recorded"


def test_mixed_abstain_and_action_calls_are_acked_distinctly():
    mixed = AIMessage(
        content="",
        tool_calls=[
            {"name": ABSTAIN_TOOL_NAME, "args": {"reason": "conflicting data"},
             "id": "c1", "type": "tool_call"},
            {"name": "calculator", "args": {"expression": "1 + 1"},
             "id": "c2", "type": "tool_call"},
        ],
    )
    model = ScriptedChatModel(script=[mixed])
    graph = build_guarded_agent(model, _tools())

    result = graph.invoke(initial_state("Ambiguous request."))

    assert result["outcome"] == "abstained"
    acks = {m.name: m.content for m in result["messages"] if isinstance(m, ToolMessage)}
    assert acks[ABSTAIN_TOOL_NAME] == "abstention recorded"
    assert acks["calculator"] == "not executed: agent abstained this turn"


def test_step_cap_halts_runaway_tool_looping():
    # Script exhausts to its last entry and repeats it forever: an agent that
    # calls the calculator on every turn and never answers.
    model = ScriptedChatModel(script=[ai_tool_call("calculator", {"expression": "1 + 1"})])
    graph = build_guarded_agent(model, _tools(), max_steps=3)

    result = graph.invoke(initial_state("Loop forever."))

    assert result["outcome"] == "step_cap"
    assert result["steps"] == 3
    # The dangling tool call at the cap was closed, not executed.
    final = result["messages"][-1]
    assert isinstance(final, ToolMessage)
    assert "step cap" in final.content


def test_step_cap_beats_recursion_limit_at_high_max_steps():
    # With max_steps above ~11 the default recursion_limit (25) would raise
    # GraphRecursionError before our cap, bypassing the finalize nodes.
    # build_guarded_agent derives the limit from max_steps to prevent that.
    model = ScriptedChatModel(script=[ai_tool_call("calculator", {"expression": "1 + 1"})])
    graph = build_guarded_agent(model, _tools(), max_steps=15)

    result = graph.invoke(initial_state("Loop forever."))

    assert result["outcome"] == "step_cap"
    assert result["steps"] == 15


def test_tool_exception_surfaces_in_baseline_compatible_format():
    # 1e300 ** 2 raises OverflowError inside the tool; ToolNode must surface
    # it in the same typed-JSON shape the baseline uses.
    model = ScriptedChatModel(
        script=[
            ai_tool_call("calculator", {"expression": "1e300 ** 2"}),
            AIMessage("That overflowed."),
        ]
    )
    graph = build_guarded_agent(model, _tools())

    result = graph.invoke(initial_state("Compute a huge number."))

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    payload = json.loads(tool_messages[0].content)
    # The calculator catches OverflowError itself and returns a typed error;
    # either way the model sees {"error": {"type": ...}} — never a stack trace.
    assert payload["error"]["type"] in ("invalid_expression", "tool_exception")


def test_multiple_tool_rounds_within_cap():
    model = ScriptedChatModel(
        script=[
            ai_tool_call("lookup_inventory", {"item_id": "SKU-1042"}, "call_1"),
            ai_tool_call("calculator", {"expression": "17 * 2"}, "call_2"),
            AIMessage("Two shipments would be 34 units."),
        ]
    )
    graph = build_guarded_agent(model, _tools(), max_steps=8)

    result = graph.invoke(initial_state("Double the stock of SKU-1042."))

    assert result["outcome"] == "answered"
    assert result["steps"] == 3
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.name for m in tool_messages] == ["lookup_inventory", "calculator"]
