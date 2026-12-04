"""Compare two kappa reports' agentevals verdicts trace by trace (no API calls).

Measures judge rerun drift directly: on the traces both reports graded,
how many verdicts match, which flipped, and Cohen's kappa between the runs.

Usage:
    uv run python scripts/kappa_drift.py runs/<report-a>.json runs/<report-b>.json
"""

import json
import sys
from pathlib import Path

from agentaudit.scoring import cohens_kappa


def compare(a: dict, b: dict) -> dict:
    rows_a = {r["trace_id"]: r for r in a["rows"]}
    rows_b = {r["trace_id"]: r for r in b["rows"]}
    shared = sorted(rows_a.keys() & rows_b.keys())
    pairs = [(rows_a[t]["agentevals_correct"], rows_b[t]["agentevals_correct"]) for t in shared]
    flipped = [
        {"trace_id": t, "spec_id": rows_a[t]["spec_id"], "agent": rows_a[t]["agent"],
         "a": rows_a[t]["agentevals_correct"], "b": rows_b[t]["agentevals_correct"]}
        for t in shared
        if rows_a[t]["agentevals_correct"] != rows_b[t]["agentevals_correct"]
    ]
    return {
        "judge_models": [a.get("judge_model"), b.get("judge_model")],
        "n_shared": len(shared),
        "only_in_a": len(rows_a.keys() - rows_b.keys()),
        "only_in_b": len(rows_b.keys() - rows_a.keys()),
        "same_verdict": len(shared) - len(flipped),
        "run_to_run_kappa": cohens_kappa(pairs).__dict__ if pairs else None,
        "flipped": flipped,
    }


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(compare(a, b), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
