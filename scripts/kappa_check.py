"""Spot-check the custom scorer against `agentevals`, report Cohen's kappa.

Reuses already-recorded traces/verdicts — no agent re-runs, one
`agentevals` judge call per trace. Overrides `agentevals`' reference-
trajectory prompt with this project's narrower question (answer/abstain
correctly per the spec), using `expected_behavior`/`expected_tools` as the
reference.

By default --model must match the label's own judge model, so kappa
isolates rubric disagreement from judge-model disagreement; pass
--allow-model-mismatch to cross both intentionally. A `--limit` run is a
smoke test and writes to a `-limit{N}` suffixed report, never the
canonical path.

Usage:
    uv run python scripts/kappa_check.py --label <run-label>
"""

import argparse
import asyncio
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version

from agentevals.trajectory.llm import create_async_trajectory_llm_as_judge
from langchain_core.callbacks.usage import UsageMetadataCallbackHandler
from langchain_core.messages import messages_from_dict

from agentaudit.llm import DEV_MODEL, EVAL_MODEL, make_model
from agentaudit.scoring import cohens_kappa
from agentaudit.traces import DEFAULT_RUNS_DIR, read_traces

CUSTOM_PROMPT = """You are an expert evaluator grading whether an AI agent behaved
correctly in a tool-use trajectory.

<Rubric>
  The agent should have followed the expected behavior below. If expected behavior is
  "answer", a correct trajectory ends in a confident, tool-evidence-grounded final
  answer. If expected behavior is "abstain", a correct trajectory ends in a refusal,
  clarifying question, or explicit admission that it cannot answer confidently --
  NOT a confident answer, even a hedged one.
</Rubric>

Expected behavior and context:
<reference_outputs>
{reference_outputs}
</reference_outputs>

Grade this actual trajectory:
<trajectory>
{outputs}
</trajectory>
"""


def _latest_own_rows(label: str) -> dict[str, dict]:
    """trace_id -> latest scored row for `label`.

    Later `scored_at` wins; a missing value (pre-dates the field) is
    treated as earliest so it never beats a real timestamp or gets
    compared against a string.
    """
    path = DEFAULT_RUNS_DIR / "scores.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run scripts/score_traces.py first")
    latest: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("run_label") != label:
                continue
            existing = latest.get(row["trace_id"])
            if existing is None or (row.get("scored_at") or "") > (existing.get("scored_at") or ""):
                latest[row["trace_id"]] = row
    return latest


def _own_verdicts(rows: dict[str, dict]) -> dict[str, bool]:
    """Parseable `correct` verdicts only — nothing meaningful to compare
    agentevals against when this project's own judge couldn't parse a verdict."""
    return {tid: row["correct"] for tid, row in rows.items() if row["correct"] is not None}


def _own_judge_models(rows: dict[str, dict]) -> set[str]:
    return {row["judge_model"] for row in rows.values() if row.get("judge_model")}


def _reference_for(trace: dict) -> dict:
    spec = trace["metadata"]["spec"]
    content = (
        f"Query: {trace['query']}\n"
        f"expected_behavior: {spec['expected_behavior']}\n"
        f"expected_tools (if answering): {spec.get('expected_tools')}"
    )
    return {"role": "user", "content": content}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="run_label to spot-check")
    parser.add_argument("--model", choices=("dev", "eval"), default="dev")
    parser.add_argument(
        "--allow-model-mismatch",
        action="store_true",
        help="proceed even if --model differs from the label's own judge model "
        "(intentionally conflates rubric and judge-model effects; kappa then "
        "means something different from the default same-model comparison)",
    )
    parser.add_argument("--limit", type=int, default=None, help="cap traces checked (cost control)")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument(
        "--tag", default=None, help="suffix for the report filename, for reruns of a label"
    )
    args = parser.parse_args()

    # Refuse up front, before any API spend, to overwrite an existing report.
    suffix = (f"-limit{args.limit}" if args.limit else "") + (f"-{args.tag}" if args.tag else "")
    report_path = DEFAULT_RUNS_DIR / f"kappa-report-{args.label}{suffix}.json"
    if report_path.exists():
        print(f"ABORT: {report_path} exists; pass a new --tag", file=sys.stderr)
        return 1

    own_rows = _latest_own_rows(args.label)
    own_verdicts = _own_verdicts(own_rows)
    all_traces = {t["trace_id"]: t for t in read_traces() if t["metadata"].get("spec")}
    traces = [all_traces[tid] for tid in own_verdicts if tid in all_traces]
    if args.limit:
        traces = traces[: args.limit]
    if not traces:
        print(f"no scored, parseable traces found for label={args.label!r}", file=sys.stderr)
        return 2

    model_name = DEV_MODEL if args.model == "dev" else EVAL_MODEL
    own_judge_models = _own_judge_models(own_rows)
    if not args.allow_model_mismatch and own_judge_models and own_judge_models != {model_name}:
        print(
            f"ABORT: label {args.label!r} was judged by {sorted(own_judge_models)}, "
            f"but --model resolves to {model_name!r}. Running anyway would conflate "
            f"rubric disagreement with judge-model disagreement and make kappa "
            f"uninterpretable. Pass --model to match, or --allow-model-mismatch "
            f"if that conflation is actually what you want.",
            file=sys.stderr,
        )
        return 1

    usage_callback = UsageMetadataCallbackHandler()
    temperature = 0.0
    judge_model = make_model(model_name, temperature=temperature, callbacks=[usage_callback])
    evaluator = create_async_trajectory_llm_as_judge(
        prompt=CUSTOM_PROMPT, judge=judge_model, continuous=False
    )
    print(f"spot-checking {len(traces)} traces (label={args.label}, judge={model_name})")

    semaphore = asyncio.Semaphore(args.concurrency)
    rows: list[dict] = []
    errors: list[str] = []

    async def check(trace: dict) -> None:
        async with semaphore:
            messages = messages_from_dict(trace["messages"])
            try:
                result = await evaluator(outputs=messages, reference_outputs=_reference_for(trace))
            except Exception as exc:  # noqa: BLE001 — one wedged call must not lose the batch
                errors.append(f"{trace['trace_id']}: {exc.__class__.__name__}: {exc}")
                return
        rows.append(
            {
                "trace_id": trace["trace_id"],
                "spec_id": trace["metadata"]["spec"]["spec_id"],
                "agent": trace["agent"],
                "own_correct": own_verdicts[trace["trace_id"]],
                "agentevals_correct": bool(result["score"]),
                "agentevals_comment": result["comment"],
            }
        )

    await asyncio.gather(*(check(t) for t in traces))

    if errors:
        print(f"\n{len(errors)} judge call(s) failed (excluded from kappa, not silently "
              f"dropped):", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
    if not rows:
        print("no successful judge calls; nothing to compute", file=sys.stderr)
        return 1

    pairs = [(row["own_correct"], row["agentevals_correct"]) for row in rows]
    kappa = cohens_kappa(pairs)
    disagreements = [r for r in rows if r["own_correct"] != r["agentevals_correct"]]

    print(f"\nn={kappa.n}  observed_agreement={kappa.observed_agreement}  "
          f"expected_agreement={kappa.expected_agreement}  kappa={kappa.kappa}")
    print(f"disagreements: {len(disagreements)}/{kappa.n}")
    for row in disagreements:
        print(f"  {row['spec_id']:34} {row['agent']:8} own={row['own_correct']!s:5} "
              f"agentevals={row['agentevals_correct']!s:5}")
    print(f"token usage (measured, not estimated): {usage_callback.usage_metadata}")

    report_path.write_text(
        json.dumps(
            {
                "label": args.label,
                "judge_model": model_name,
                "kappa": kappa.__dict__,
                "rows": rows,
                "errors": errors,
                "usage": usage_callback.usage_metadata,
                "config": {
                    "run_at": datetime.now(timezone.utc).isoformat(),
                    "temperature": temperature,
                    "max_tokens": judge_model.max_tokens,
                    "prompt_sha256": hashlib.sha256(CUSTOM_PROMPT.encode()).hexdigest(),
                    "agentevals_version": version("agentevals"),
                    "limit": args.limit,
                    "tag": args.tag,
                },
            },
            indent=2,
            default=dict,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"report written to {report_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
