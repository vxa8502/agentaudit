"""One real end-to-end query through the guarded agent.

Requires ANTHROPIC_API_KEY. Uses Haiku 4.5 and MemorySaver checkpointing,
which does not survive a process restart.

Usage:
    uv run python scripts/demo.py ["your query"]
    uv run python scripts/demo.py --with-sage ["your query"]

--with-sage pre-flights Sage's health, spawns the Sage MCP server
(127.0.0.1:8765, logging to runs/sage_mcp_server.log), and tears it down
afterwards. Every run appends a full trajectory to runs/traces.jsonl.
"""

import asyncio
import sys
import time

from langgraph.checkpoint.memory import MemorySaver

from agentaudit.agents import build_guarded_agent, initial_state
from agentaudit.agents.guarded import DEFAULT_MAX_STEPS
from agentaudit.llm import DEV_MODEL, make_model
from agentaudit.mcp_server.sage_client import fetch_health, is_healthy
from agentaudit.runner import SageSession
from agentaudit.tools import calculator, make_flaky_lookup
from agentaudit.traces import DEFAULT_RUNS_DIR, record_trace

DEFAULT_QUERY = (
    "Look up the stock for SKU-1042 and tell me how many units two full "
    "restocks of the same size would add."
)
DEFAULT_SAGE_QUERY = (
    "Recommend wireless headphones for running, then use the stock lookup to "
    "check availability of the top pick as SKU-1042."
)


async def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--with-sage"]
    with_sage = "--with-sage" in sys.argv[1:]
    query = args[0] if args else (DEFAULT_SAGE_QUERY if with_sage else DEFAULT_QUERY)

    tools = [calculator, make_flaky_lookup("ok")]
    metadata: dict = {"max_steps": DEFAULT_MAX_STEPS, "with_sage": with_sage}
    session = None
    try:
        if with_sage:
            health = await fetch_health()
            metadata["sage_health"] = health
            print(f"sage health: {health}")
            if not is_healthy(health):
                print("warning: sage is degraded — trace will record it, but "
                      "do not treat this run as scored evidence")

            session = SageSession(base_url_override=None, runs_dir=DEFAULT_RUNS_DIR)
            sage_tools = await session.start()
            print(f"loaded MCP tools: {[t.name for t in sage_tools]}")
            tools.extend(sage_tools)

        graph = build_guarded_agent(make_model(), tools, checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "demo"}}

        print(f"query: {query}\n")
        started = time.monotonic()
        result = await graph.ainvoke(initial_state(query), config)
        duration_s = time.monotonic() - started

        for message in result["messages"]:
            message.pretty_print()

        record = record_trace(
            agent="guarded",
            model=DEV_MODEL,
            query=query,
            outcome=result["outcome"],
            steps=result["steps"],
            messages=result["messages"],
            duration_s=duration_s,
            metadata=metadata,
        )
        print(
            f"\noutcome={result['outcome']} steps={result['steps']} "
            f"duration={record.duration_s}s usage={record.usage}"
        )
        print(f"trace {record.trace_id} appended to {DEFAULT_RUNS_DIR / 'traces.jsonl'}")
    finally:
        if session is not None:
            session.stop()


if __name__ == "__main__":
    asyncio.run(main())
