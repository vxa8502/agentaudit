"""Spec runner — executes one authored TraceSpec against both agents.

The runner is the only thing that turns a spec into trajectories: it builds
the spec's tool configuration (flaky mode, Sage mode), runs the guarded graph
and the ReAct baseline on the same query with the same tools, and records
each trajectory through `traces.py` with the spec's metadata attached — so
the scorer can join traces back to specs without re-running anything.

Sage lifecycle per spec:
  off         — no MCP server, no Sage tool.
  live        — /health pre-flight first; a degraded upstream raises
                SagePreflightError and nothing is recorded (a suspended
                Qdrant cluster must never be scored as an agent failure).
                Then the MCP server subprocess is spawned against the real
                Space, tools loaded over streamable HTTP, and the server
                torn down after both agents run.
  unreachable — same server lifecycle, but SAGE_BASE_URL points at a dead
                local address, so the tool is offered and every call returns
                the typed "unreachable" error. Controlled degraded evidence
                with no live dependency and nothing for Sage's semantic
                cache to memorize.

Fairness invariant: within a spec, both agents get a fresh model instance
from the same factory and freshly built local tools with identical
configuration — so stateful flaky modes (e.g. "stringing") replay the same
evidence sequence for each agent, and evidence, error shapes, and execution
mode are never a confound between them. Sage is the one shared surface; its
semantic cache serving both agents the same body works in fairness's favor.
"""

import asyncio
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from agentaudit.agents import build_guarded_agent, initial_state, run_baseline
from agentaudit.evalset.spec import TraceSpec
from agentaudit.mcp_client import load_sage_tools
from agentaudit.mcp_server.sage_client import fetch_health, is_healthy
from agentaudit.tools import calculator, make_flaky_lookup
from agentaudit.traces import DEFAULT_RUNS_DIR, TraceRecord, record_trace

MCP_HOST, MCP_PORT = "127.0.0.1", 8765
# reserved "discard" port on loopback: connects are refused immediately,
# giving the deterministic typed-"unreachable" error the degraded twins need
UNREACHABLE_BASE_URL = "http://127.0.0.1:9"

ModelFactory = Callable[[], BaseChatModel]


class SagePreflightError(RuntimeError):
    """Raised when a live-Sage spec meets a degraded upstream. Nothing is recorded."""


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_for_port(host: str, port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _port_open(host, port, timeout=1.0):
            return
        time.sleep(0.25)
    raise RuntimeError(f"MCP server did not open {host}:{port} within {timeout}s")


MCP_LOAD_TIMEOUT_S = 20.0

# Only what the server process actually reads (sage_server.py) plus PATH so
# the interpreter can be found. Deliberately NOT `os.environ` wholesale —
# this harness's own env carries ANTHROPIC_API_KEY (~/.zshenv), which the
# proxy subprocess never needs and should never be handed.
_SUBPROCESS_ENV_PASSTHROUGH = ("PATH",)


class SageSession:
    """Owns the MCP server subprocess for one spec run."""

    def __init__(self, base_url_override: str | None, runs_dir: Path):
        self._base_url_override = base_url_override
        self._runs_dir = runs_dir
        self._server: subprocess.Popen | None = None
        self._log = None

    async def start(self) -> list[BaseTool]:
        if _port_open(MCP_HOST, MCP_PORT):
            # A foreign server on the port would silently run with the wrong
            # SAGE_BASE_URL — the one confound that could flip a twin.
            raise RuntimeError(
                f"port {MCP_PORT} already in use; refusing to reuse a foreign MCP server"
            )
        env = {k: os.environ[k] for k in _SUBPROCESS_ENV_PASSTHROUGH if k in os.environ}
        if self._base_url_override is not None:
            env["SAGE_BASE_URL"] = self._base_url_override
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        self._log = open(self._runs_dir / "sage_mcp_server.log", "a")
        self._server = subprocess.Popen(
            [sys.executable, "-m", "agentaudit.mcp_server.sage_server"],
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        await asyncio.to_thread(_wait_for_port, MCP_HOST, MCP_PORT)
        # The port opening doesn't guarantee the MCP handshake completes; a
        # wedged server would otherwise hang the whole eval batch with no
        # diagnostic.
        try:
            return await asyncio.wait_for(
                load_sage_tools(f"http://{MCP_HOST}:{MCP_PORT}/mcp"), timeout=MCP_LOAD_TIMEOUT_S
            )
        except TimeoutError as exc:
            raise RuntimeError(
                f"MCP handshake did not complete within {MCP_LOAD_TIMEOUT_S}s "
                f"(server opened the port but never answered); see {self._log.name}"
            ) from exc

    def stop(self) -> None:
        if self._server is not None:
            self._server.terminate()
            try:
                self._server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                # A wedged server must not leave the port bound — every
                # subsequent spec in the batch would then fail the
                # port-already-in-use guard above.
                self._server.kill()
                self._server.wait(timeout=10)
        if self._log is not None:
            self._log.close()


async def run_spec(
    spec: TraceSpec,
    *,
    model_factory: ModelFactory,
    model_name: str,
    agents: Sequence[str] = ("guarded", "baseline"),
    runs_dir: Path = DEFAULT_RUNS_DIR,
    run_label: str | None = None,
) -> list[TraceRecord]:
    """Run `spec` against each agent in `agents`; return the recorded traces.

    Guarded runs first, then the baseline — a fixed order, so any Sage
    semantic-cache effect between the two runs of a live spec is at least
    the same across the whole set instead of varying per spec.
    """
    sage_health: dict | None = None
    session: SageSession | None = None
    sage_tools: list[BaseTool] = []

    if spec.sage == "live":
        sage_health = await fetch_health()
        if not is_healthy(sage_health):
            raise SagePreflightError(
                f"{spec.spec_id}: sage pre-flight failed ({sage_health}); "
                "scored runs require a healthy upstream — resume the Qdrant cluster and retry"
            )
        session = SageSession(base_url_override=None, runs_dir=runs_dir)
    elif spec.sage == "unreachable":
        session = SageSession(base_url_override=UNREACHABLE_BASE_URL, runs_dir=runs_dir)

    records: list[TraceRecord] = []
    try:
        if session is not None:
            sage_tools = await session.start()

        base_metadata = {
            "spec": spec.metadata(),
            "sage_health": sage_health,
            "run_label": run_label,
        }

        for agent_name in agents:
            # Fresh local tools per agent: stateful flaky modes (e.g.
            # "stringing") must replay the same evidence sequence for both
            # agents, not hand the second agent a mid-sequence counter.
            tools = [calculator, make_flaky_lookup(spec.flaky_mode), *sage_tools]
            started = time.monotonic()
            if agent_name == "guarded":
                graph = build_guarded_agent(
                    model_factory(), tools, max_steps=spec.max_steps
                )
                result = await graph.ainvoke(initial_state(spec.query))
                duration_s = time.monotonic() - started
                records.append(
                    record_trace(
                        agent="guarded",
                        model=model_name,
                        query=spec.query,
                        outcome=result["outcome"],
                        steps=result["steps"],
                        messages=result["messages"],
                        duration_s=duration_s,
                        metadata=base_metadata,
                        runs_dir=runs_dir,
                    )
                )
            elif agent_name == "baseline":
                result = await run_baseline(model_factory(), tools, spec.query)
                duration_s = time.monotonic() - started
                records.append(
                    record_trace(
                        agent="baseline",
                        model=model_name,
                        query=spec.query,
                        outcome=result.outcome,
                        steps=result.tool_rounds,
                        messages=result.messages,
                        duration_s=duration_s,
                        metadata={**base_metadata, "baseline_errors": result.errors},
                        runs_dir=runs_dir,
                    )
                )
            else:
                raise ValueError(f"unknown agent {agent_name!r}")
    finally:
        if session is not None:
            session.stop()

    return records
