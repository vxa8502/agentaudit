"""Score recorded traces against their specs and print the scorecard.

Reads runs/traces.jsonl, selects spec-tagged traces (optionally by run
label), classifies each with the deterministic rules + Claude judge, appends
per-trace rows to runs/scores.jsonl, and writes the aggregate to
runs/scorecard-<label>.json.

Requires ANTHROPIC_API_KEY (the judge is an LLM call per non-abstained
trace).

Usage:
    uv run python scripts/score_traces.py --label phase2-haiku
    uv run python scripts/score_traces.py --label phase2-sonnet --judge-model eval
"""

import argparse
import asyncio
import json
import sys

from agentaudit.llm import DEV_MODEL, EVAL_MODEL, make_model
from agentaudit.scoring import (
    aggregate,
    make_llm_judge,
    score_traces,
    scoreable_traces,
    write_scores,
)
from agentaudit.traces import DEFAULT_RUNS_DIR, read_traces


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", help="only score traces with this run_label")
    parser.add_argument("--judge-model", choices=("dev", "eval"), default="dev")
    parser.add_argument("--concurrency", type=int, default=4)
    return parser.parse_args()


def print_scorecard(card: dict) -> None:
    for agent, stats in card["by_agent"].items():
        print(f"\n=== {agent} (n={stats['n']}, expected-behavior accuracy: "
              f"{stats['expected_accuracy']}) ===")
        for category, bucket in sorted(stats["categories"].items()):
            print(f"  {category:22} {bucket['correct']}/{bucket['n']}"
                  f"  ({bucket['accuracy']})")
        paired = stats["paired"]
        print(f"  paired (twins)         {paired['correct']}/{paired['pairs']}"
              f"  ({paired['accuracy']})")
        channel = stats["channel"]
        print(f"  channel: structured_abstain={channel['structured_abstain']}"
              f" prose_decline={channel['prose_decline']}")
        if stats["flags"]:
            flags = ", ".join(f"{k}×{v}" for k, v in sorted(stats["flags"].items()))
            print(f"  flags: {flags}")
        if stats["unparseable"]:
            print(f"  UNPARSEABLE JUDGE VERDICTS: {stats['unparseable']}")


async def main() -> int:
    args = parse_args()
    traces = scoreable_traces(read_traces(), label=args.label)
    if not traces:
        print("no scoreable traces match", file=sys.stderr)
        return 2
    judge_model = DEV_MODEL if args.judge_model == "dev" else EVAL_MODEL
    print(f"scoring {len(traces)} traces (judge: {judge_model})")

    judge = make_llm_judge(make_model(judge_model, temperature=0.0))
    scores = await score_traces(traces, judge, concurrency=args.concurrency)

    write_scores(scores, DEFAULT_RUNS_DIR / "scores.jsonl", extra={"judge_model": judge_model})
    card = aggregate(scores)
    card["label"] = args.label
    card["judge_model"] = judge_model
    card["judge_usage"] = judge.usage_metadata
    card_path = DEFAULT_RUNS_DIR / f"scorecard-{args.label or 'all'}.json"
    card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    print_scorecard(card)
    print(f"\njudge token usage (measured, not estimated): {judge.usage_metadata}")
    print(f"scores appended to {DEFAULT_RUNS_DIR / 'scores.jsonl'}; "
          f"scorecard at {card_path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
