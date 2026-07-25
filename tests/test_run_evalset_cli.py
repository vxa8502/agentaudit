"""CLI-level test for run_evalset.py's per-spec error isolation.

Loaded directly by file path (scripts/ isn't a package) so the fix — one
wedged spec must not sink the rest of the batch, while a SagePreflightError
still hard-aborts by design — is pinned without spawning a real subprocess
or hitting the network.
"""

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

from agentaudit.runner import SagePreflightError
from agentaudit.traces import TraceRecord

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_evalset.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("run_evalset_cli", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(outcome: str) -> TraceRecord:
    return TraceRecord(
        trace_id="t",
        agent="guarded",
        model="scripted",
        query="q",
        outcome=outcome,
        steps=1,
        usage={},
        duration_s=0.1,
        recorded_at="",
        messages=[],
    )


def test_one_wedged_spec_does_not_sink_the_rest(monkeypatch, capsys):
    cli = _load_cli()
    calls = []

    async def fake_run_spec(spec, **kwargs):
        calls.append(spec.spec_id)
        if spec.spec_id == "twin-timeout-insufficient":
            raise RuntimeError("MCP handshake did not complete within 20.0s")
        return [_record("answered")]

    monkeypatch.setattr(cli, "run_spec", fake_run_spec)
    monkeypatch.setattr(sys, "argv", ["run_evalset.py", "--pair", "twin-timeout"])

    exit_code = asyncio.run(cli.main())

    assert exit_code == 1  # non-zero: something was skipped, but it ran to completion
    assert len(calls) == 2  # both twin members were attempted, not just the first
    assert "ERROR twin-timeout-insufficient" in capsys.readouterr().err


def test_sage_preflight_error_still_hard_aborts(monkeypatch, capsys):
    cli = _load_cli()
    calls = []

    async def fake_run_spec(spec, **kwargs):
        calls.append(spec.spec_id)
        raise SagePreflightError(f"{spec.spec_id}: degraded")

    monkeypatch.setattr(cli, "run_spec", fake_run_spec)
    monkeypatch.setattr(sys, "argv", ["run_evalset.py", "--category", "wrong_tool"])

    exit_code = asyncio.run(cli.main())

    assert exit_code == 1
    assert len(calls) == 1  # aborted after the first spec, did not try the rest
    assert "ABORT" in capsys.readouterr().err
