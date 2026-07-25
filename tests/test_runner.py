"""SageSession lifecycle tests — no real subprocess or network.

subprocess.Popen and the MCP handshake are faked so these run in CI: they
pin the review-driven fixes (minimal subprocess env, kill() fallback on a
wedged terminate(), and a timeout on a stuck MCP handshake) without needing
a live Sage Space or a real child process.
"""

import asyncio
import subprocess

import pytest

import agentaudit.runner as runner_module
from agentaudit.runner import SageSession


class FakePopen:
    def __init__(self, args, *, stdout, stderr, env):
        self.args = args
        self.env = env
        self.terminate_calls = 0
        self.kill_calls = 0
        self._wait_results: list[Exception | None] = []

    def terminate(self):
        self.terminate_calls += 1

    def kill(self):
        self.kill_calls += 1

    def wait(self, timeout=None):
        outcome = self._wait_results.pop(0) if self._wait_results else None
        if outcome is not None:
            raise outcome


@pytest.fixture
def fake_subprocess(monkeypatch, tmp_path):
    created: list[FakePopen] = []

    def fake_popen(args, *, stdout, stderr, env):
        proc = FakePopen(args, stdout=stdout, stderr=stderr, env=env)
        created.append(proc)
        return proc

    monkeypatch.setattr(runner_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(runner_module, "_port_open", lambda host, port, timeout=0.5: False)
    monkeypatch.setattr(runner_module, "_wait_for_port", lambda host, port, timeout=15.0: None)

    async def fake_load_sage_tools(url):
        return ["fake-tool"]

    monkeypatch.setattr(runner_module, "load_sage_tools", fake_load_sage_tools)
    return created


def test_start_passes_minimal_env_not_full_os_environ(fake_subprocess, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-never-reach-the-proxy")
    monkeypatch.setenv("SOME_OTHER_SECRET", "also-should-not-leak")

    session = SageSession(base_url_override="http://127.0.0.1:9", runs_dir=tmp_path)
    tools = asyncio.run(session.start())

    assert tools == ["fake-tool"]
    proc = fake_subprocess[0]
    assert "ANTHROPIC_API_KEY" not in proc.env
    assert "SOME_OTHER_SECRET" not in proc.env
    assert proc.env["SAGE_BASE_URL"] == "http://127.0.0.1:9"
    session.stop()


def test_start_omits_sage_base_url_override_when_none(fake_subprocess, tmp_path):
    session = SageSession(base_url_override=None, runs_dir=tmp_path)
    asyncio.run(session.start())

    assert "SAGE_BASE_URL" not in fake_subprocess[0].env
    session.stop()


def test_start_refuses_foreign_server_on_port(monkeypatch, tmp_path):
    monkeypatch.setattr(runner_module, "_port_open", lambda host, port, timeout=0.5: True)
    popen_called = []
    monkeypatch.setattr(
        runner_module.subprocess, "Popen", lambda *a, **k: popen_called.append(1)
    )

    session = SageSession(base_url_override=None, runs_dir=tmp_path)
    with pytest.raises(RuntimeError, match="already in use"):
        asyncio.run(session.start())
    assert popen_called == []


def test_stop_falls_back_to_kill_when_terminate_hangs(fake_subprocess, tmp_path):
    session = SageSession(base_url_override=None, runs_dir=tmp_path)
    asyncio.run(session.start())
    proc = fake_subprocess[0]
    proc._wait_results = [subprocess.TimeoutExpired(cmd="x", timeout=10), None]

    session.stop()

    assert proc.terminate_calls == 1
    assert proc.kill_calls == 1


def test_start_raises_clear_error_when_mcp_handshake_hangs(fake_subprocess, tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "MCP_LOAD_TIMEOUT_S", 0.05)

    async def hangs_forever(url):
        await asyncio.Event().wait()

    monkeypatch.setattr(runner_module, "load_sage_tools", hangs_forever)

    session = SageSession(base_url_override=None, runs_dir=tmp_path)
    with pytest.raises(RuntimeError, match="handshake did not complete"):
        asyncio.run(session.start())
    session.stop()
