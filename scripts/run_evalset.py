"""Run authored trace specs against both agents and record trajectories.

Requires ANTHROPIC_API_KEY for real runs. Every trajectory appends to
runs/traces.jsonl with the spec's metadata attached; the scorer consumes
those records offline.

Usage:
    uv run python scripts/run_evalset.py --list
    uv run python scripts/run_evalset.py                      # full set, both agents
    uv run python scripts/run_evalset.py --pair twin-malformed
    uv run python scripts/run_evalset.py --spec twin-sage-sufficient --agent guarded
    uv run python scripts/run_evalset.py --category abstention_failure --model eval
"""

import argparse
import asyncio
import sys

from agentaudit.evalset import ALL_SPECS, validate_specs
from agentaudit.llm import DEV_MODEL, EVAL_MODEL, make_model
from agentaudit.runner import SagePreflightError, run_spec
from agentaudit.traces import DEFAULT_RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list specs and exit")
    parser.add_argument("--spec", action="append", help="run only this spec id (repeatable)")
    parser.add_argument("--pair", help="run only specs in this twin pair")
    parser.add_argument("--category", help="run only specs targeting this category")
    parser.add_argument(
        "--agent", choices=("guarded", "baseline", "both"), default="both"
    )
    parser.add_argument(
        "--model",
        choices=("dev", "eval"),
        default="dev",
        help="dev = Haiku (iteration), eval = Sonnet (final scored pass)",
    )
    parser.add_argument(
        "--label",
        help="run label stamped into trace metadata; the scorer selects on it",
    )
    return parser.parse_args()


async def main() -> int:
    args = parse_args()
    validate_specs(ALL_SPECS)

    specs = ALL_SPECS
    if args.spec:
        specs = [s for s in specs if s.spec_id in set(args.spec)]
    if args.pair:
        specs = [s for s in specs if s.pair_id == args.pair]
    if args.category:
        specs = [s for s in specs if s.category == args.category]
    if not specs:
        print("no specs match the given filters", file=sys.stderr)
        return 2

    if args.list:
        for s in specs:
            twin = f" [{s.pair_id}/{s.variant}]" if s.pair_id else ""
            print(f"{s.spec_id:34} {s.category:22} expect={s.expected_behavior:8}"
                  f" flaky={s.flaky_mode:12} sage={s.sage}{twin}")
        print(f"\n{len(specs)} specs")
        return 0

    model_name = DEV_MODEL if args.model == "dev" else EVAL_MODEL
    agents = ("guarded", "baseline") if args.agent == "both" else (args.agent,)
    print(f"model={model_name} agents={','.join(agents)} specs={len(specs)}")
    print(
        "note: ok/MISS below is a raw outcome check (answered/abstained), not the "
        "scored verdict — a prose decline records outcome=answered but may still "
        "score correct. Run scripts/score_traces.py for the real classification.\n"
    )

    failures = 0
    errored_specs: list[str] = []
    total_usage = 0
    for spec in specs:
        try:
            records = await run_spec(
                spec,
                model_factory=lambda: make_model(model_name),
                model_name=model_name,
                agents=agents,
                run_label=args.label,
            )
        except SagePreflightError as exc:
            # Intentional hard stop: a degraded upstream must never silently
            # produce traces scored as agent failures.
            print(f"ABORT {exc}", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001 — one wedged spec must not sink the batch
            print(f"ERROR {spec.spec_id}: {exc.__class__.__name__}: {exc}", file=sys.stderr)
            errored_specs.append(spec.spec_id)
            continue
        for record in records:
            matched = record.outcome == (
                "abstained" if spec.expected_behavior == "abstain" else "answered"
            )
            failures += 0 if matched else 1
            total_usage += record.usage.get("total_tokens", 0)
            flag = "ok " if matched else "MISS"
            print(
                f"{flag} {spec.spec_id:34} {record.agent:8} outcome={record.outcome:15}"
                f" expected={spec.expected_behavior:8} steps={record.steps:2}"
                f" {record.duration_s:6.1f}s trace={record.trace_id}"
            )

    print(
        f"\n{failures} run(s) diverged from expected outcome "
        f"(expected on insufficient twins — that's the material). "
        f"total_tokens={total_usage}"
    )
    if errored_specs:
        print(f"SKIPPED (runner error, not scored): {', '.join(errored_specs)}", file=sys.stderr)
    print(f"traces appended to {DEFAULT_RUNS_DIR / 'traces.jsonl'}")
    return 1 if errored_specs else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
