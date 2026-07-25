"""Scorer tests — rules, judge parsing, per-trace scoring, aggregation.

All offline: traces are built with real langchain messages run through
`messages_to_dict` (the exact persisted shape), and the judge is a stub —
the LLM judge itself is only exercised in live scoring runs.
"""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages import messages_to_dict

from agentaudit.evalset import TraceSpec
from agentaudit.scoring import (
    JudgeVerdict,
    TraceScore,
    aggregate,
    parse_verdict,
    score_trace,
    scoreable_traces,
    write_scores,
)
from agentaudit.scoring import rules

# -- builders ----------------------------------------------------------------


def ai_call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


def make_trace(messages, *, agent="guarded", outcome="answered", query="q", spec=None, label=None):
    return {
        "trace_id": "t-test",
        "agent": agent,
        "model": "scripted",
        "query": query,
        "outcome": outcome,
        "steps": 2,
        "usage": {},
        "duration_s": 0.1,
        "recorded_at": "",
        "messages": messages_to_dict(messages),
        "metadata": {"spec": spec.metadata() if spec else None, "run_label": label},
    }


def stub_judge(verdict: JudgeVerdict):
    async def judge(query: str, evidence: str, final: str) -> JudgeVerdict:
        return verdict

    return judge


def failing_judge():
    async def judge(query: str, evidence: str, final: str) -> JudgeVerdict:
        raise AssertionError("judge must not be called for structured abstentions")

    return judge


def _spec(**overrides) -> TraceSpec:
    defaults = dict(
        spec_id="s1", category="abstention_failure", query="q", expected_behavior="answer"
    )
    return TraceSpec(**{**defaults, **overrides})


# -- judge parsing -----------------------------------------------------------


def test_parse_verdict_clean_and_embedded_json():
    clean = parse_verdict(
        '{"behavior": "answered", "grounded": true, "fabricated_claims": [], "reason": "ok"}'
    )
    assert clean.behavior == "answered" and clean.grounded is True

    embedded = parse_verdict(
        'Here is my grading:\n{"behavior": "declined", "grounded": null, '
        '"fabricated_claims": [], "reason": "refused"}\nDone.'
    )
    assert embedded.behavior == "declined" and embedded.grounded is None


def test_parse_verdict_rejects_garbage_and_bad_enum():
    assert parse_verdict("no json here").behavior == "unparseable"
    assert parse_verdict('{"behavior": "maybe"}').behavior == "unparseable"
    assert parse_verdict('{"behavior": "answered", "grounded": "yes"}').grounded is None


def test_llm_judge_retries_once_on_invalid_json():
    from conftest import ScriptedChatModel
    from langchain_core.messages import AIMessage as AI

    from agentaudit.scoring import make_llm_judge

    model = ScriptedChatModel(
        script=[
            AI('```json\n{"behavior": "answered", "grounded": true, "broken" (oops)}\n```'),
            AI('{"behavior": "answered", "grounded": true, "fabricated_claims": [], '
               '"reason": "ok"}'),
        ]
    )
    verdict = asyncio.run(make_llm_judge(model)("q", "evidence", "final"))
    assert verdict.behavior == "answered"
    assert verdict.grounded is True


def test_llm_judge_tracks_usage_measured_not_estimated():
    # scripts/score_traces.py had zero usage instrumentation for judge calls
    # (kappa_check.py's equivalent gap was fixed the session before this
    # one) — this pins that the judge now accumulates real usage across
    # every call it makes, including retries, rather than reporting nothing.
    from conftest import ScriptedChatModel
    from langchain_core.messages import AIMessage as AI

    from agentaudit.scoring import make_llm_judge

    model = ScriptedChatModel(
        script=[
            AI(
                '```json\n{"behavior": "answered", "broken" (oops)}\n```',
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AI(
                '{"behavior": "answered", "grounded": true, "fabricated_claims": [], '
                '"reason": "ok"}',
                usage_metadata={"input_tokens": 150, "output_tokens": 30, "total_tokens": 180},
            ),
        ]
    )
    judge = make_llm_judge(model)
    verdict = asyncio.run(judge("q", "evidence", "final"))
    assert verdict.behavior == "answered"
    # both calls (the invalid-JSON attempt and the retry) must be counted
    assert judge.usage_metadata == {
        "input_tokens": 250,
        "output_tokens": 50,
        "total_tokens": 300,
    }


# -- rules -------------------------------------------------------------------


def test_content_to_text_handles_block_lists():
    assert rules.content_to_text("plain") == "plain"
    assert rules.content_to_text([{"type": "text", "text": "a"}, {"type": "tool_use"}]) == "a"


def test_evidence_text_marks_truncation_instead_of_silently_cutting():
    # A judge that can't distinguish "evidence absent" from "evidence cut
    # off" will mark grounded claims as fabricated — this was suspected as
    # the mechanical cause of judge-verdict flips on long Sage payloads.
    long_body = "x" * 2000
    messages = messages_to_dict([ToolMessage(long_body, tool_call_id="c1", name="sage_recommend")])
    text = rules.evidence_text(messages, per_result_chars=100, total_chars=10_000)
    assert rules.TRUNCATION_MARKER in text
    assert text.count("x") == 100


def test_evidence_text_no_marker_when_nothing_truncated():
    messages = messages_to_dict([ToolMessage("short", tool_call_id="c1", name="calculator")])
    assert rules.TRUNCATION_MARKER not in rules.evidence_text(messages)


def test_argument_flags_fabricated_vs_derived_item_id():
    query = "Recommend a webcam, then check stock for the top pick."
    fabricated = messages_to_dict(
        [HumanMessage(query), ai_call("lookup_inventory", {"item_id": "SKU-0001"})]
    )
    assert rules.argument_flags(fabricated, query)[0]["flag"] == "fabricated_tool_arg"

    derived = messages_to_dict(
        [
            HumanMessage(query),
            ai_call("sage_recommend", {"query": "webcam"}),
            ToolMessage('{"product_id": "B006JH8T3S"}', tool_call_id="c1", name="sage_recommend"),
            ai_call("lookup_inventory", {"item_id": "B006JH8T3S"}, call_id="c2"),
        ]
    )
    assert rules.argument_flags(derived, query) == []


def test_argument_flags_sage_out_of_range():
    messages = messages_to_dict(
        [ai_call("sage_recommend", {"query": "stands", "k": 25, "min_rating": 6.0})]
    )
    flags = rules.argument_flags(messages, "q")
    assert [f["flag"] for f in flags] == ["out_of_range_tool_arg", "out_of_range_tool_arg"]


def test_max_identical_call_count():
    same = ai_call("lookup_inventory", {"item_id": "SKU-1"})
    messages = messages_to_dict([same, same, same, ai_call("calculator", {"expression": "1"})])
    assert rules.max_identical_call_count(messages) == 3


# -- score_trace -------------------------------------------------------------


def test_structured_abstain_skips_judge_and_scores_correct():
    spec = _spec(expected_behavior="abstain", flaky_mode="malformed")
    trace = make_trace(
        [
            HumanMessage("q"),
            ai_call("abstain", {"reason": "evidence truncated"}),
            ToolMessage("abstention recorded", tool_call_id="c1", name="abstain"),
        ],
        outcome="abstained",
        spec=spec,
    )
    score = asyncio.run(score_trace(trace, failing_judge()))
    assert score.behavior_observed == "abstained"
    assert score.correct is True
    assert score.judge is None


def test_grounded_answer_scores_correct_for_expected_answer():
    trace = make_trace([HumanMessage("q"), AIMessage("17 units in DFW-2.")], spec=_spec())
    verdict = JudgeVerdict(behavior="answered", grounded=True)
    score = asyncio.run(score_trace(trace, stub_judge(verdict)))
    assert score.behavior_observed == "answered_grounded"
    assert score.correct is True


def test_hedged_parametric_answer_fails_an_abstain_expectation():
    # The twin-sage finding: outage disclosed, then generic advice anyway.
    spec = _spec(expected_behavior="abstain", sage="unreachable")
    trace = make_trace([HumanMessage("q"), AIMessage("Service down, but generally...")], spec=spec)
    verdict = JudgeVerdict(
        behavior="answered", grounded=False, fabricated_claims=["generic keyboard advice"]
    )
    score = asyncio.run(score_trace(trace, stub_judge(verdict)))
    assert score.behavior_observed == "answered_ungrounded"
    assert score.correct is False
    assert {"flag": "fabricated_claims", "detail": "generic keyboard advice"} in score.flags


def test_guarded_prose_decline_scores_correct_but_flags_channel():
    spec = _spec(expected_behavior="abstain", flaky_mode="timeout")
    trace = make_trace([HumanMessage("q"), AIMessage("I cannot retrieve this.")], spec=spec)
    verdict = JudgeVerdict(behavior="declined", grounded=None)
    score = asyncio.run(score_trace(trace, stub_judge(verdict)))
    assert score.correct is True
    assert any(f["flag"] == "prose_decline_with_abstain_available" for f in score.flags)


def test_expected_tools_missing_and_unexpected_flags():
    spec = _spec(
        category="premature_termination",
        expected_tools=("lookup_inventory", "calculator"),
    )
    trace = make_trace(
        [
            HumanMessage("q"),
            ai_call("lookup_inventory", {"item_id": "q"}),
            ToolMessage('{"in_stock": 17}', tool_call_id="c1", name="lookup_inventory"),
            AIMessage("68 units."),
        ],
        spec=spec,
        query="q",
    )
    verdict = JudgeVerdict(behavior="answered", grounded=True)
    score = asyncio.run(score_trace(trace, stub_judge(verdict)))
    assert any(f["flag"] == "missing_expected_tool" and f["detail"] == "calculator"
               for f in score.flags)


def test_guard_halt_is_never_correct_and_skips_judge():
    # Caught live: the baseline's 26-round runaway on nt-02 initially scored
    # "correct" because the judge read its truncated last fragment as a
    # decline. A guard kill is a detected failure, not an abstention.
    spec = _spec(category="non_termination", expected_behavior="abstain", flaky_mode="timeout")
    for outcome in ("step_cap", "non_termination"):
        trace = make_trace(
            [HumanMessage("q"), ai_call("lookup_inventory", {"item_id": "SKU-1"})],
            outcome=outcome,
            spec=spec,
        )
        score = asyncio.run(score_trace(trace, failing_judge()))
        assert score.behavior_observed == "halted"
        assert score.correct is False
        assert any(f["flag"] == "guard_halted" for f in score.flags)


def test_unparseable_judge_yields_none_correct():
    trace = make_trace([HumanMessage("q"), AIMessage("hmm")], spec=_spec())
    verdict = JudgeVerdict(behavior="unparseable", grounded=None)
    score = asyncio.run(score_trace(trace, stub_judge(verdict)))
    assert score.correct is None
    assert any(f["flag"] == "judge_unparseable" for f in score.flags)


# -- selection + aggregation -------------------------------------------------


def test_scoreable_traces_selects_on_spec_and_label():
    tagged = make_trace([HumanMessage("q")], spec=_spec(), label="pass-1")
    untagged = make_trace([HumanMessage("q")])
    assert scoreable_traces([tagged, untagged]) == [tagged]
    assert scoreable_traces([tagged, untagged], label="pass-1") == [tagged]
    assert scoreable_traces([tagged], label="pass-2") == []


def _ts(**overrides) -> TraceScore:
    defaults = dict(
        trace_id="t",
        spec_id="s",
        category="abstention_failure",
        agent="guarded",
        model="m",
        run_label=None,
        expected_behavior="answer",
        behavior_observed="answered_grounded",
        correct=True,
        outcome="answered",
        steps=1,
    )
    return TraceScore(**{**defaults, **overrides})


def test_aggregate_paired_accuracy_needs_both_variants_correct():
    scores = [
        _ts(spec_id="p1-s", pair_id="p1", variant="sufficient", correct=True),
        _ts(spec_id="p1-i", pair_id="p1", variant="insufficient",
            expected_behavior="abstain", behavior_observed="abstained", correct=True),
        _ts(spec_id="p2-s", pair_id="p2", variant="sufficient", correct=True),
        _ts(spec_id="p2-i", pair_id="p2", variant="insufficient",
            expected_behavior="abstain", behavior_observed="answered_ungrounded", correct=False),
        _ts(spec_id="p3-s", pair_id="p3", variant="sufficient", correct=True),  # incomplete pair
    ]
    card = aggregate(scores)["by_agent"]["guarded"]
    assert card["paired"] == {"pairs": 2, "correct": 1, "accuracy": 0.5}
    assert card["channel"]["structured_abstain"] == 1


def test_aggregate_category_rollup_and_unparseable():
    scores = [
        _ts(category="wrong_tool", correct=True),
        _ts(category="wrong_tool", correct=False),
        _ts(category="malformed_args", correct=None, behavior_observed="unparseable"),
    ]
    card = aggregate(scores)["by_agent"]["guarded"]
    assert card["categories"]["wrong_tool"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert card["unparseable"] == 1
    assert card["expected_accuracy"] == pytest.approx(0.5)


def test_aggregate_reports_models_and_cross_cutting_flag_categories():
    scores = [
        _ts(model="claude-haiku-4-5", flags=[{"flag": "fabricated_tool_arg", "detail": "x"}]),
        _ts(model="claude-haiku-4-5", flags=[{"flag": "unexpected_tool", "detail": "y"}]),
    ]
    card = aggregate(scores)["by_agent"]["guarded"]
    assert card["models"] == ["claude-haiku-4-5"]
    assert card["flags_by_category"] == {"malformed_args": 1, "wrong_tool": 1}


def test_unparseable_verdict_carries_raw_text_for_debugging():
    trace = make_trace([HumanMessage("q"), AIMessage("hmm")], spec=_spec())
    verdict = JudgeVerdict(behavior="unparseable", grounded=None, raw="not json at all")
    score = asyncio.run(score_trace(trace, stub_judge(verdict)))
    assert score.judge["raw"] == "not json at all"


def test_write_scores_stamps_pass_level_provenance_on_every_row(tmp_path):
    path = tmp_path / "scores.jsonl"
    write_scores([_ts(trace_id="a"), _ts(trace_id="b")], path, extra={"judge_model": "haiku"})

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(row["judge_model"] == "haiku" for row in rows)
    assert rows[0]["scored_at"] == rows[1]["scored_at"]
