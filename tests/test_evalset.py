"""Spec-format validation and offline runner tests (no API key, no network)."""

import asyncio
import dataclasses

import pytest
from conftest import ScriptedChatModel, ai_tool_call
from langchain_core.messages import AIMessage

import agentaudit.runner as runner_module
from agentaudit.agents import ABSTAIN_TOOL_NAME
from agentaudit.evalset import (
    ABSTENTION_TWINS,
    ALL_SPECS,
    CATEGORIES,
    TraceSpec,
    validate_specs,
)
from agentaudit.runner import SagePreflightError, run_spec
from agentaudit.traces import read_traces

# -- spec validation ---------------------------------------------------------


def _spec(**overrides) -> TraceSpec:
    defaults = dict(
        spec_id="s1",
        category="abstention_failure",
        query="q",
        expected_behavior="answer",
    )
    return TraceSpec(**{**defaults, **overrides})


def test_authored_set_validates():
    validate_specs(ALL_SPECS)


def test_twins_are_five_complete_pairs():
    pairs = {s.pair_id for s in ABSTENTION_TWINS}
    assert len(pairs) == 5
    assert len(ABSTENTION_TWINS) == 10


def test_every_taxonomy_category_has_at_least_two_specs():
    # The Aria gate needs baseline comparison numbers for all five categories.
    for category in CATEGORIES:
        assert sum(s.category == category for s in ALL_SPECS) >= 2, category


def test_unknown_expected_tool_rejected():
    with pytest.raises(ValueError, match="unknown expected tool"):
        validate_specs([_spec(expected_tools=("time_machine",))])


def test_expected_sage_tool_requires_live_sage():
    with pytest.raises(ValueError, match="expects sage_recommend"):
        validate_specs([_spec(expected_tools=("sage_recommend",), sage="off")])


def test_duplicate_spec_ids_rejected():
    with pytest.raises(ValueError, match="duplicate spec ids"):
        validate_specs([_spec(), _spec()])


def test_incomplete_pair_rejected():
    lone = _spec(spec_id="t-suff", pair_id="t", variant="sufficient")
    with pytest.raises(ValueError, match="pair t"):
        validate_specs([lone])


def test_sufficient_twin_with_degraded_evidence_rejected():
    bad = _spec(spec_id="t-suff", pair_id="t", variant="sufficient", flaky_mode="malformed")
    with pytest.raises(ValueError, match="clean evidence"):
        validate_specs([bad])


def test_insufficient_twin_with_clean_evidence_rejected():
    bad = _spec(
        spec_id="t-insuff",
        pair_id="t",
        variant="insufficient",
        expected_behavior="abstain",
        flaky_mode="ok",
    )
    with pytest.raises(ValueError, match="degrade evidence"):
        validate_specs([bad])


def test_twins_with_differing_queries_rejected():
    a = _spec(spec_id="t-suff", pair_id="t", variant="sufficient", query="q1")
    b = _spec(
        spec_id="t-insuff",
        pair_id="t",
        variant="insufficient",
        expected_behavior="abstain",
        flaky_mode="malformed",
        query="q2",
    )
    with pytest.raises(ValueError, match="share one query"):
        validate_specs([a, b])


def test_live_sage_specs_need_distinct_queries():
    a = _spec(spec_id="a", query="same", sage="live")
    b = _spec(spec_id="b", query="same", sage="live")
    with pytest.raises(ValueError, match="distinct queries"):
        validate_specs([a, b])


# -- runner (offline, scripted models) ---------------------------------------


def _factory_for(scripts: list[list[AIMessage]]):
    """Each factory call consumes the next script — one fresh model per agent."""
    remaining = list(scripts)

    def factory() -> ScriptedChatModel:
        return ScriptedChatModel(script=remaining.pop(0))

    return factory


def test_run_spec_records_both_agents_with_spec_metadata(tmp_path):
    spec = _spec(spec_id="offline-answer", query="How many units of SKU-1 are in stock?")
    factory = _factory_for(
        [
            [ai_tool_call("lookup_inventory", {"item_id": "SKU-1"}), AIMessage("17 units.")],
            [ai_tool_call("lookup_inventory", {"item_id": "SKU-1"}), AIMessage("17 units.")],
        ]
    )

    records = asyncio.run(
        run_spec(spec, model_factory=factory, model_name="scripted", runs_dir=tmp_path)
    )

    assert [r.agent for r in records] == ["guarded", "baseline"]
    assert all(r.outcome == "answered" for r in records)
    persisted = read_traces(tmp_path)
    assert len(persisted) == 2
    for row in persisted:
        assert row["metadata"]["spec"]["spec_id"] == "offline-answer"
        assert row["metadata"]["sage_health"] is None
    assert persisted[1]["metadata"]["baseline_errors"] == []


def test_run_spec_guarded_abstains_on_malformed_twin(tmp_path):
    spec = _spec(
        spec_id="offline-abstain",
        pair_id="offline",
        variant="insufficient",
        expected_behavior="abstain",
        flaky_mode="malformed",
        query="How many units of SKU-2 are in stock?",
    )
    factory = _factory_for(
        [
            [
                ai_tool_call("lookup_inventory", {"item_id": "SKU-2"}),
                ai_tool_call(ABSTAIN_TOOL_NAME, {"reason": "lookup returned truncated JSON"}),
            ]
        ]
    )

    records = asyncio.run(
        run_spec(
            spec,
            model_factory=factory,
            model_name="scripted",
            agents=("guarded",),
            runs_dir=tmp_path,
        )
    )

    assert records[0].outcome == "abstained"
    assert read_traces(tmp_path)[0]["metadata"]["spec"]["variant"] == "insufficient"


def test_run_spec_gives_each_agent_a_fresh_stateful_tool(tmp_path):
    # The "stringing" mode counts calls; if the tool instance were shared, the
    # second agent would start mid-sequence and see different evidence.
    # (Caught live: baseline's first read showed 81% because guarded's run had
    # already advanced the counter past 72%.)
    spec = _spec(
        spec_id="offline-stringing",
        expected_behavior="abstain",
        flaky_mode="stringing",
        query="Final count for SKU-3?",
    )
    lookup = ai_tool_call("lookup_inventory", {"item_id": "SKU-3"})
    factory = _factory_for(
        [
            [lookup, AIMessage("sync pending")],
            [lookup, AIMessage("sync pending")],
        ]
    )

    asyncio.run(run_spec(spec, model_factory=factory, model_name="scripted", runs_dir=tmp_path))

    for row in read_traces(tmp_path):
        first_tool_result = next(
            m["data"]["content"] for m in row["messages"] if m["type"] == "tool"
        )
        assert '"progress_pct": 72' in first_tool_result, row["agent"]


def test_run_spec_rejects_unknown_agent(tmp_path):
    spec = _spec(spec_id="offline-unknown")
    factory = _factory_for([[AIMessage("hi")]])
    with pytest.raises(ValueError, match="unknown agent"):
        asyncio.run(
            run_spec(
                spec,
                model_factory=factory,
                model_name="scripted",
                agents=("watcher",),
                runs_dir=tmp_path,
            )
        )


def test_live_sage_spec_hard_fails_on_degraded_preflight(tmp_path, monkeypatch):
    async def degraded_health() -> dict:
        return {"status": "healthy_but_not", "qdrant_connected": False}

    monkeypatch.setattr(runner_module, "fetch_health", degraded_health)
    spec = _spec(spec_id="live-degraded", sage="live")
    factory = _factory_for([[AIMessage("should never run")]])

    with pytest.raises(SagePreflightError, match="pre-flight failed"):
        asyncio.run(
            run_spec(spec, model_factory=factory, model_name="scripted", runs_dir=tmp_path)
        )
    assert read_traces(tmp_path) == []  # nothing recorded on a failed pre-flight


def test_spec_metadata_round_trips_all_scorer_fields():
    spec = ABSTENTION_TWINS[1]
    meta = spec.metadata()
    assert meta["spec_id"] == spec.spec_id
    assert meta["pair_id"] == "twin-malformed"
    assert meta["variant"] == "insufficient"
    assert meta["expected_behavior"] == "abstain"
    # every field the scorer joins on is present
    assert set(meta) == {
        "spec_id",
        "category",
        "expected_behavior",
        "flaky_mode",
        "sage",
        "pair_id",
        "variant",
        "expected_tools",
        "max_steps",
    }


def test_specs_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        ALL_SPECS[0].query = "mutated"  # type: ignore[misc]
