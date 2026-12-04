"""Bootstrap 95% CIs for the saved kappa figures (no API calls).

Resamples by spec (each spec's guarded and baseline traces together).
Covers each kappa report's scorer-vs-agentevals kappa, the same kappa
restricted to traces shared with another report, and run-to-run kappa
between two reports.

Usage:
    uv run python scripts/kappa_ci.py runs/<report>.json [runs/<rerun>.json]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from agentaudit.scoring import bootstrap_kappa_ci, cohens_kappa


def _clusters(rows: list[dict], key) -> list[list[tuple[bool, bool]]]:
    by_spec: dict[str, list] = defaultdict(list)
    for r in rows:
        by_spec[r["spec_id"]].append(key(r))
    return list(by_spec.values())


def _summary(clusters) -> dict:
    pairs = [p for c in clusters for p in c]
    lo, hi = bootstrap_kappa_ci(clusters)
    return {"n": len(pairs), "specs": len(clusters), "kappa": cohens_kappa(pairs).kappa,
            "ci95": [lo, hi]}


def own_vs_agentevals(r: dict) -> tuple[bool, bool]:
    return r["own_correct"], r["agentevals_correct"]


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    reports = {p: json.loads(Path(p).read_text()) for p in sys.argv[1:]}
    out: dict = {}
    for path, rep in reports.items():
        out[path] = _summary(_clusters(rep["rows"], own_vs_agentevals))
    if len(reports) == 2:
        (pa, a), (pb, b) = reports.items()
        rows_b = {r["trace_id"]: r for r in b["rows"]}
        shared_a = [r for r in a["rows"] if r["trace_id"] in rows_b]
        shared_b = [rows_b[r["trace_id"]] for r in shared_a]
        out["shared_traces"] = {
            pa: _summary(_clusters(shared_a, own_vs_agentevals)),
            pb: _summary(_clusters(shared_b, own_vs_agentevals)),
            "run_to_run": _summary(_clusters(
                [{"spec_id": r["spec_id"],
                  "pair": (r["agentevals_correct"], rows_b[r["trace_id"]]["agentevals_correct"])}
                 for r in shared_a],
                lambda r: r["pair"])),
        }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
