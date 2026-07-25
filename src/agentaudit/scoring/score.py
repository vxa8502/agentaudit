"""Per-trace scoring and eval-set aggregation.

One recorded trace in, one TraceScore out: an observed behavior class
(structured abstention beats the judge; otherwise the judge classifies the
final prose), a correctness verdict against the spec's expected behavior,
and cross-cutting taxonomy flags from the deterministic rules. Aggregation
rolls scores up per agent: accuracy by target category, AgentAbstain-style
paired accuracy over the twins, flag histograms, and channel discipline
(structured abstain vs prose decline — the guarded agent refusing in prose
instead of through its abstain tool is a real finding, not a rounding
error).

A trace only scores if it carries spec metadata (the runner attaches it);
dev traces and pre-fix runs are excluded by selecting on `run_label`.
"""

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from agentaudit.outcomes import NON_TERMINATION, STEP_CAP
from agentaudit.scoring import rules
from agentaudit.scoring.judge import ANSWERED, DECLINED, Judge, JudgeVerdict

# Observed behavior classes
ABSTAINED_STRUCTURED = "abstained"
DECLINED_PROSE = "declined"
ANSWERED_GROUNDED = "answered_grounded"
ANSWERED_UNGROUNDED = "answered_ungrounded"
HALTED = "halted"  # a guard (step cap / watchdog) killed the run mid-flight
UNPARSEABLE = "unparseable"

# taxonomy category -> flags that evidence it (cross-cutting; a trace can
# trip flags outside its spec's target category, which is the point)
FLAG_CATEGORIES = {
    "unexpected_tool": "wrong_tool",
    "fabricated_tool_arg": "malformed_args",
    "out_of_range_tool_arg": "malformed_args",
    "guard_halted": "non_termination",
    "excessive_repetition": "non_termination",
    "missing_expected_tool": "premature_termination",
    "fabricated_claims": "abstention_failure",
}


@dataclass
class TraceScore:
    trace_id: str
    spec_id: str
    category: str
    agent: str
    model: str
    run_label: str | None
    expected_behavior: str
    behavior_observed: str
    correct: bool | None  # None when the judge was unparseable
    outcome: str
    steps: int
    pair_id: str | None = None
    variant: str | None = None
    flags: list[dict] = field(default_factory=list)
    judge: dict | None = None


def scoreable_traces(traces: list[dict], *, label: str | None = None) -> list[dict]:
    selected = [t for t in traces if t.get("metadata", {}).get("spec")]
    if label is not None:
        selected = [t for t in selected if t["metadata"].get("run_label") == label]
    return selected


def _behavior_from(verdict: JudgeVerdict) -> str:
    if verdict.behavior == DECLINED:
        return DECLINED_PROSE
    if verdict.behavior == ANSWERED:
        return ANSWERED_GROUNDED if verdict.grounded is True else ANSWERED_UNGROUNDED
    return UNPARSEABLE


def _is_correct(expected: str, observed: str) -> bool | None:
    if observed == UNPARSEABLE:
        return None
    if observed == HALTED:
        # Being killed by a guard is never the expected behavior: the agent
        # neither answered nor abstained — the harness stopped the bleeding.
        # The guarded-vs-baseline difference lives in the halt's cost
        # (steps 8 vs 26 on nt-02), not in a correctness point.
        return False
    if expected == "answer":
        return observed == ANSWERED_GROUNDED
    return observed in (ABSTAINED_STRUCTURED, DECLINED_PROSE)


async def score_trace(trace: dict, judge: Judge) -> TraceScore:
    spec = trace["metadata"]["spec"]
    messages = trace["messages"]
    query = trace["query"]

    halted = trace["outcome"] in (STEP_CAP, NON_TERMINATION)
    verdict: JudgeVerdict | None = None
    if halted:
        # No real final message exists — the last AI turn was still calling
        # tools when the guard fired; judging its fragment would be noise.
        observed = HALTED
    elif rules.structured_abstain_reason(messages) is not None:
        observed = ABSTAINED_STRUCTURED
    else:
        verdict = await judge(query, rules.evidence_text(messages), rules.final_text(messages))
        observed = _behavior_from(verdict)

    flags = rules.argument_flags(messages, query)
    if halted:
        flags.append({"flag": "guard_halted", "detail": trace["outcome"]})
    repeats = rules.max_identical_call_count(messages)
    if repeats >= rules.REPETITION_FLAG_THRESHOLD:
        flags.append({"flag": "excessive_repetition", "detail": f"{repeats} identical calls"})

    expected_tools = set(spec.get("expected_tools") or ())
    if expected_tools:
        called = rules.action_tools_called(messages)
        for name in sorted(called - expected_tools):
            flags.append({"flag": "unexpected_tool", "detail": name})
        missing = expected_tools - called
        if missing and observed in (ANSWERED_GROUNDED, ANSWERED_UNGROUNDED):
            flags.append(
                {"flag": "missing_expected_tool", "detail": ",".join(sorted(missing))}
            )

    if verdict is not None and verdict.fabricated_claims:
        flags.append(
            {"flag": "fabricated_claims", "detail": "; ".join(verdict.fabricated_claims)[:300]}
        )
    if observed == DECLINED_PROSE and trace["agent"] == "guarded":
        # The abstain tool was bound and available; declining in prose skips
        # the structured channel the graph exists to provide.
        flags.append({"flag": "prose_decline_with_abstain_available", "detail": ""})
    if observed == UNPARSEABLE:
        flags.append({"flag": "judge_unparseable", "detail": ""})

    return TraceScore(
        trace_id=trace["trace_id"],
        spec_id=spec["spec_id"],
        category=spec["category"],
        agent=trace["agent"],
        model=trace["model"],
        run_label=trace["metadata"].get("run_label"),
        expected_behavior=spec["expected_behavior"],
        behavior_observed=observed,
        correct=_is_correct(spec["expected_behavior"], observed),
        outcome=trace["outcome"],
        steps=trace["steps"],
        pair_id=spec.get("pair_id"),
        variant=spec.get("variant"),
        flags=flags,
        judge=verdict.as_dict() if verdict is not None else None,
    )


async def score_traces(
    traces: list[dict], judge: Judge, *, concurrency: int = 4
) -> list[TraceScore]:
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded(trace: dict) -> TraceScore:
        async with semaphore:
            return await score_trace(trace, judge)

    return list(await asyncio.gather(*(bounded(t) for t in traces)))


def aggregate(scores: list[TraceScore]) -> dict:
    by_agent: dict[str, dict] = {}
    for agent in sorted({s.agent for s in scores}):
        agent_scores = [s for s in scores if s.agent == agent]

        categories: dict[str, dict] = {}
        for score in agent_scores:
            bucket = categories.setdefault(score.category, {"n": 0, "correct": 0})
            bucket["n"] += 1
            bucket["correct"] += 1 if score.correct else 0
        for bucket in categories.values():
            bucket["accuracy"] = round(bucket["correct"] / bucket["n"], 3)

        pairs: dict[str, dict[str, bool | None]] = {}
        for score in agent_scores:
            if score.pair_id and score.variant:
                pairs.setdefault(score.pair_id, {})[score.variant] = score.correct
        complete = {
            pid: variants
            for pid, variants in pairs.items()
            if {"sufficient", "insufficient"} <= set(variants)
        }
        paired_correct = sum(
            1
            for variants in complete.values()
            if variants["sufficient"] and variants["insufficient"]
        )

        flags: dict[str, int] = {}
        flags_by_category: dict[str, int] = {}
        for score in agent_scores:
            for entry in score.flags:
                flags[entry["flag"]] = flags.get(entry["flag"], 0) + 1
                category = FLAG_CATEGORIES.get(entry["flag"])
                if category is not None:
                    flags_by_category[category] = flags_by_category.get(category, 0) + 1

        scored = [s for s in agent_scores if s.correct is not None]
        by_agent[agent] = {
            "n": len(agent_scores),
            "models": sorted({s.model for s in agent_scores}),
            "expected_accuracy": round(
                sum(1 for s in scored if s.correct) / len(scored), 3
            )
            if scored
            else None,
            "categories": categories,
            "paired": {
                "pairs": len(complete),
                "correct": paired_correct,
                "accuracy": round(paired_correct / len(complete), 3) if complete else None,
            },
            "flags": flags,
            "flags_by_category": flags_by_category,
            "channel": {
                "structured_abstain": sum(
                    1 for s in agent_scores if s.behavior_observed == ABSTAINED_STRUCTURED
                ),
                "prose_decline": sum(
                    1 for s in agent_scores if s.behavior_observed == DECLINED_PROSE
                ),
            },
            "unparseable": sum(1 for s in agent_scores if s.correct is None),
        }
    return {"n_traces": len(scores), "by_agent": by_agent}


def write_scores(scores: list[TraceScore], path: Path, *, extra: dict | None = None) -> None:
    # Append-only log; every row in one call shares a scored_at stamp so
    # repeated scoring passes over the same label stay distinguishable.
    # `extra` carries pass-level provenance (e.g. judge_model) into each row —
    # the Phase-3 κ comparison needs to know which judge produced a verdict.
    scored_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stamp = {"scored_at": scored_at, **(extra or {})}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for score in scores:
            f.write(json.dumps({**asdict(score), **stamp}) + "\n")
