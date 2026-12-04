"""Offline tests for scripts/kappa_drift.py."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kappa_drift.py"
spec = importlib.util.spec_from_file_location("kappa_drift", SCRIPT)
kappa_drift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kappa_drift)


def _report(verdicts: dict[str, bool]) -> dict:
    return {"judge_model": "m", "rows": [
        {"trace_id": t, "spec_id": t, "agent": "guarded", "agentevals_correct": v}
        for t, v in verdicts.items()]}


def test_counts_flips_on_shared_traces_only():
    a = _report({"t1": True, "t2": False, "t3": True})
    b = _report({"t1": True, "t2": True, "t4": False})
    out = kappa_drift.compare(a, b)
    assert out["n_shared"] == 2
    assert out["same_verdict"] == 1
    assert [f["trace_id"] for f in out["flipped"]] == ["t2"]
    assert (out["only_in_a"], out["only_in_b"]) == (1, 1)


def test_identical_runs_give_kappa_one():
    a = _report({"t1": True, "t2": False})
    assert kappa_drift.compare(a, a)["run_to_run_kappa"]["kappa"] == 1.0
