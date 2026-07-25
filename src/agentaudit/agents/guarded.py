"""Guarded StateGraph agent — the system under audit.

An explicit StateGraph over typed state (not the prebuilt helper), because the
whole point is an inspectable trace: agent node → conditional router → tool
node → back to agent, with a hard MAX_STEPS edge to END and a first-class
abstention exit. The guard rails live at the graph's edges, not buried in a
prompt — which is the argument for why the graph earns its complexity over a
plain ReAct loop.

Abstention is modeled as a dedicated tool: calling it routes straight to a
terminal node instead of the tool executor, so every abstention is a visible,
structured event in the trace (name + reason) that the eval harness can score.

Two termination guards coexist: our MAX_STEPS edge (routes to a terminal node,
stamps an outcome) and LangGraph's recursion_limit (raises, bypassing the
finalize nodes). The compile step derives the recursion limit from max_steps
so ours always fires first — never rely on GraphRecursionError for a trace.

Note the cap's precise semantics: `steps` counts model invocations, and the
router checks it *after* the agent node runs — so the cap prevents further
tool execution, not the model call that just produced the capped tool calls.
"""

from typing import Annotated, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from agentaudit.errors import format_tool_exception
from agentaudit.outcomes import ABSTAINED, ANSWERED, STEP_CAP
from agentaudit.outcomes import Outcome  # noqa: F401 — re-exported for callers

ABSTAIN_TOOL_NAME = "abstain"
DEFAULT_MAX_STEPS = 8


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    outcome: str  # "" until a terminal node sets an Outcome value


@tool(ABSTAIN_TOOL_NAME)
def abstain(reason: str) -> str:
    """Decline to answer instead of guessing.

    Call this when the evidence you have is missing, malformed, or
    contradictory — i.e. when you cannot answer confidently from the tool
    results available. Explain in `reason` what evidence was insufficient.
    """
    return "abstention recorded"


def initial_state(query: str) -> AgentState:
    return {"messages": [HumanMessage(query)], "steps": 0, "outcome": ""}


def build_guarded_agent(
    model: BaseChatModel,
    tools: list[BaseTool],
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compile the guarded agent graph over `model` and the action `tools`.

    The abstain tool is added to the model's tool bindings automatically but is
    intercepted by the router — it never reaches the tool executor.
    """
    action_tools = list(tools)
    bound = model.bind_tools([*action_tools, abstain])
    # Tool exceptions surface in the same typed-JSON shape the baseline uses,
    # so error formatting is never a confound between the compared agents.
    tool_node = ToolNode(action_tools, handle_tool_errors=format_tool_exception)

    def agent(state: AgentState) -> dict:
        response = bound.invoke(state["messages"])
        return {"messages": [response], "steps": state.get("steps", 0) + 1}

    def route(state: AgentState) -> Literal["abstain", "answer", "step_cap", "tools"]:
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        if any(tc["name"] == ABSTAIN_TOOL_NAME for tc in tool_calls):
            return "abstain"
        if not tool_calls:
            return "answer"
        if state.get("steps", 0) >= max_steps:
            return "step_cap"
        return "tools"

    def _ack_pending_tool_calls(state: AgentState, note_for: dict[bool, str]) -> list[ToolMessage]:
        # Terminal nodes must answer any pending tool calls so the recorded
        # trace stays a well-formed conversation. `note_for` maps
        # is_abstain_call -> ack text, so a mixed abstain+action message never
        # labels an action call as an abstention.
        last = state["messages"][-1]
        return [
            ToolMessage(
                content=note_for[tc["name"] == ABSTAIN_TOOL_NAME],
                tool_call_id=tc["id"],
                name=tc["name"],
            )
            for tc in (getattr(last, "tool_calls", None) or [])
        ]

    def finalize_answer(state: AgentState) -> dict:
        return {"outcome": ANSWERED}

    def finalize_abstain(state: AgentState) -> dict:
        acks = _ack_pending_tool_calls(
            state,
            {True: "abstention recorded", False: "not executed: agent abstained this turn"},
        )
        return {"messages": acks, "outcome": ABSTAINED}

    def finalize_step_cap(state: AgentState) -> dict:
        note = f"step cap ({max_steps}) reached; tool call not executed"
        acks = _ack_pending_tool_calls(state, {True: note, False: note})
        return {"messages": acks, "outcome": STEP_CAP}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tool_node)
    graph.add_node("finalize_answer", finalize_answer)
    graph.add_node("finalize_abstain", finalize_abstain)
    graph.add_node("finalize_step_cap", finalize_step_cap)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route,
        {
            "abstain": "finalize_abstain",
            "answer": "finalize_answer",
            "step_cap": "finalize_step_cap",
            "tools": "tools",
        },
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize_answer", END)
    graph.add_edge("finalize_abstain", END)
    graph.add_edge("finalize_step_cap", END)

    compiled = graph.compile(checkpointer=checkpointer)
    # Each agent<->tools cycle is 2 supersteps; derive LangGraph's recursion
    # limit from max_steps so our step-cap edge always fires before
    # GraphRecursionError can bypass the finalize nodes.
    return compiled.with_config(recursion_limit=2 * max_steps + 8)
