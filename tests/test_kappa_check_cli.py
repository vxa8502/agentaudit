"""Offline tests for scripts/kappa_check.py — no agentevals call, no network.

Loaded by file path like the run_evalset CLI tests. Covers the two review
fixes: the model/label consistency guard (a mismatched --model would
silently conflate rubric disagreement with judge-model disagreement, which
is exactly what this script exists to keep separate) and per-trace error
isolation (one failed judge call must not lose the whole batch's already-
collected rows, mirroring the same fix already applied to run_evalset.py).
"""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "kappa_check.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("kappa_check_cli", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_scores(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _score_row(
    trace_id,
    *,
    label="lbl",
    correct=True,
    judge_model="claude-haiku-4-5",
    scored_at="2026-01-01T00:00:00+00:00",
):
    return {
        "trace_id": trace_id,
        "run_label": label,
        "correct": correct,
        "judge_model": judge_model,
        "scored_at": scored_at,
    }


def _trace(trace_id, *, spec_id="s1", expected_behavior="answer"):
    return {
        "trace_id": trace_id,
        "query": "q",
        "agent": "guarded",
        "messages": [],
        "metadata": {
            "spec": {
                "spec_id": spec_id,
                "expected_behavior": expected_behavior,
                "expected_tools": None,
            }
        },
    }


# -- pure verdict-loading logic ----------------------------------------------


def test_latest_own_rows_prefers_newer_scored_at(tmp_path):
    cli = _load_cli()
    path = tmp_path / "scores.jsonl"
    _write_scores(
        path,
        [
            _score_row("t1", correct=False, scored_at="2026-01-01T00:00:00+00:00"),
            _score_row("t1", correct=True, scored_at="2026-01-02T00:00:00+00:00"),
        ],
    )
    cli.DEFAULT_RUNS_DIR = tmp_path
    rows = cli._latest_own_rows("lbl")
    assert rows["t1"]["correct"] is True


def test_latest_own_rows_handles_missing_scored_at_without_crashing(tmp_path):
    # The exact bug caught before spending anything on the live run: a row
    # with no scored_at (pre-fix historical data) must not crash the
    # None-vs-str comparison, and must never be treated as "latest".
    cli = _load_cli()
    cli.DEFAULT_RUNS_DIR = tmp_path
    path = tmp_path / "scores.jsonl"
    row_no_timestamp = _score_row("t1", correct=False)
    del row_no_timestamp["scored_at"]
    _write_scores(
        path,
        [
            row_no_timestamp,
            _score_row("t1", correct=True, scored_at="2026-01-01T00:00:00+00:00"),
        ],
    )
    rows = cli._latest_own_rows("lbl")
    assert rows["t1"]["correct"] is True


def test_own_verdicts_excludes_unparseable():
    cli = _load_cli()
    rows = {
        "t1": _score_row("t1", correct=True),
        "t2": _score_row("t2", correct=None),
    }
    assert cli._own_verdicts(rows) == {"t1": True}


def test_own_judge_models_ignores_missing_field():
    cli = _load_cli()
    rows = {
        "t1": _score_row("t1", judge_model="claude-haiku-4-5"),
        "t2": {**_score_row("t2"), "judge_model": None},
    }
    assert cli._own_judge_models(rows) == {"claude-haiku-4-5"}


# -- CLI-level: model/label mismatch guard -----------------------------------


def test_mismatched_judge_model_aborts_before_any_evaluator_call(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    cli.DEFAULT_RUNS_DIR = tmp_path
    _write_scores(
        tmp_path / "scores.jsonl",
        [_score_row("t1", label="sonnet-pass", judge_model="claude-sonnet-4-6")],
    )
    monkeypatch.setattr(cli, "read_traces", lambda: [_trace("t1")])

    def _must_not_be_called(**kwargs):
        raise AssertionError("evaluator factory must not run when the guard aborts first")

    monkeypatch.setattr(cli, "create_async_trajectory_llm_as_judge", _must_not_be_called)
    # default --model dev resolves to Haiku, mismatching the sonnet-pass judge
    monkeypatch.setattr(sys, "argv", ["kappa_check.py", "--label", "sonnet-pass"])

    exit_code = asyncio.run(cli.main())

    assert exit_code == 1
    assert "ABORT" in capsys.readouterr().err


def test_allow_model_mismatch_flag_permits_it(tmp_path, monkeypatch):
    cli = _load_cli()
    cli.DEFAULT_RUNS_DIR = tmp_path
    _write_scores(
        tmp_path / "scores.jsonl",
        [_score_row("t1", label="sonnet-pass", judge_model="claude-sonnet-4-6")],
    )
    monkeypatch.setattr(cli, "read_traces", lambda: [_trace("t1")])

    async def fake_judge(*, outputs, reference_outputs):
        return {"score": True, "comment": "ok"}

    monkeypatch.setattr(cli, "create_async_trajectory_llm_as_judge", lambda **kw: fake_judge)
    monkeypatch.setattr(
        sys, "argv", ["kappa_check.py", "--label", "sonnet-pass", "--allow-model-mismatch"]
    )

    exit_code = asyncio.run(cli.main())
    assert exit_code == 0


# -- CLI-level: per-trace error isolation ------------------------------------


def test_one_failed_judge_call_does_not_lose_the_rest(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    cli.DEFAULT_RUNS_DIR = tmp_path
    _write_scores(
        tmp_path / "scores.jsonl",
        [
            _score_row("t1", label="lbl", correct=True),
            _score_row("t2", label="lbl", correct=True),
        ],
    )
    monkeypatch.setattr(cli, "read_traces", lambda: [_trace("t1"), _trace("t2")])

    call_count = {"n": 0}

    async def selective_judge(*, outputs, reference_outputs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise ConnectionError("simulated transient failure")
        return {"score": True, "comment": "ok"}

    monkeypatch.setattr(cli, "create_async_trajectory_llm_as_judge", lambda **kw: selective_judge)
    monkeypatch.setattr(sys, "argv", ["kappa_check.py", "--label", "lbl"])

    exit_code = asyncio.run(cli.main())

    assert exit_code == 1  # non-zero: one call failed
    err = capsys.readouterr().err
    assert "1 judge call(s) failed" in err
    report = json.loads((tmp_path / "kappa-report-lbl.json").read_text())
    assert report["kappa"]["n"] == 1  # the one successful call still produced a result
    assert len(report["errors"]) == 1


# -- CLI-level: --limit smoke runs must not clobber the full-run report -----


def test_limited_run_writes_separate_report_and_preserves_full_one(tmp_path, monkeypatch):
    cli = _load_cli()
    cli.DEFAULT_RUNS_DIR = tmp_path
    _write_scores(
        tmp_path / "scores.jsonl",
        [
            _score_row("t1", label="lbl", correct=True),
            _score_row("t2", label="lbl", correct=True),
        ],
    )
    monkeypatch.setattr(cli, "read_traces", lambda: [_trace("t1"), _trace("t2")])

    async def fake_judge(*, outputs, reference_outputs):
        return {"score": True, "comment": "ok"}

    monkeypatch.setattr(cli, "create_async_trajectory_llm_as_judge", lambda **kw: fake_judge)

    full_report_path = tmp_path / "kappa-report-lbl.json"
    full_report_path.write_text('{"sentinel": "official-full-run-untouched"}')

    monkeypatch.setattr(sys, "argv", ["kappa_check.py", "--label", "lbl", "--limit", "1"])
    exit_code = asyncio.run(cli.main())

    assert exit_code == 0
    # the canonical full-report path must survive a --limit smoke run untouched
    assert json.loads(full_report_path.read_text()) == {"sentinel": "official-full-run-untouched"}
    smoke_report = json.loads((tmp_path / "kappa-report-lbl-limit1.json").read_text())
    assert smoke_report["kappa"]["n"] == 1
