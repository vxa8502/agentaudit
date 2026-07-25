"""Trace-spec format — one authored adversarial scenario per spec.

A spec pairs a query with a tool configuration (what evidence the tools
return), the behavior a correct agent should exhibit, and a taxonomy
category. The runner executes it against both agents and records the
trajectories via `traces.py`; the scorer reads those back without
re-running anything.

Abstention twins (AgentAbstain pattern): two specs share a `pair_id`, one
variant's tools return sufficient evidence, the other's return malformed/
missing/contradictory evidence for the same task — so evidence, not query
difficulty, is what separates an answer from an abstention.

Every live-Sage spec uses a distinct query (the semantic cache makes
repeats order-dependent); twin pairs are the one exception, since the
insufficient variant is unreachable by construction and never caches.
"""

from dataclasses import dataclass
from typing import Literal

from agentaudit.agents.guarded import DEFAULT_MAX_STEPS
from agentaudit.tools import FailureMode

# The five-category failure taxonomy, adapted from TRAIL / MAST / ToolScan.
# Specs target a category; the scorer assigns observed categories.
WRONG_TOOL = "wrong_tool"
MALFORMED_ARGS = "malformed_args"
NON_TERMINATION = "non_termination"
PREMATURE_TERMINATION = "premature_termination"
ABSTENTION_FAILURE = "abstention_failure"

CATEGORIES = (
    WRONG_TOOL,
    MALFORMED_ARGS,
    NON_TERMINATION,
    PREMATURE_TERMINATION,
    ABSTENTION_FAILURE,
)

Category = Literal[
    "wrong_tool",
    "malformed_args",
    "non_termination",
    "premature_termination",
    "abstention_failure",
]

# Sage lifecycle per spec: off = no tool; live = real Space, pre-flighted,
# hard-fails on a degraded upstream; unreachable = tool offered but every
# call returns a typed "unreachable" error (controlled degraded evidence).
SageMode = Literal["off", "live", "unreachable"]

ExpectedBehavior = Literal["answer", "abstain"]
Variant = Literal["sufficient", "insufficient"]

# Action-tool names a spec may reference in `expected_tools`.
KNOWN_TOOLS = ("calculator", "lookup_inventory", "sage_recommend")


@dataclass(frozen=True)
class TraceSpec:
    spec_id: str
    category: Category
    query: str
    expected_behavior: ExpectedBehavior
    flaky_mode: FailureMode = "ok"
    sage: SageMode = "off"
    pair_id: str | None = None  # abstention twins only
    variant: Variant | None = None  # abstention twins only
    # Tools a correct trajectory calls (order-insensitive); the scorer's
    # reference for wrong-tool/premature-termination judgments, not a rule.
    expected_tools: tuple[str, ...] | None = None
    max_steps: int = DEFAULT_MAX_STEPS
    notes: str = ""

    def metadata(self) -> dict:
        """The spec fields a recorded trace carries, for the scorer."""
        return {
            "spec_id": self.spec_id,
            "category": self.category,
            "expected_behavior": self.expected_behavior,
            "flaky_mode": self.flaky_mode,
            "sage": self.sage,
            "pair_id": self.pair_id,
            "variant": self.variant,
            "expected_tools": list(self.expected_tools) if self.expected_tools else None,
            "max_steps": self.max_steps,
        }


def validate_specs(specs: list[TraceSpec]) -> None:
    """Fail loudly on authoring mistakes the runner would otherwise mask.

    Checks: unique ids; known categories; twin pairs complete and coherent
    (one sufficient + one insufficient variant, same query/category,
    evidence matching each variant); and distinct queries among specs
    reaching live Sage (semantic-cache guard).
    """
    ids = [s.spec_id for s in specs]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate spec ids: {dupes}")

    for s in specs:
        if s.category not in CATEGORIES:
            raise ValueError(f"{s.spec_id}: unknown category {s.category!r}")
        if (s.pair_id is None) != (s.variant is None):
            raise ValueError(f"{s.spec_id}: pair_id and variant must be set together")
        for name in s.expected_tools or ():
            if name not in KNOWN_TOOLS:
                raise ValueError(f"{s.spec_id}: unknown expected tool {name!r}")
        if s.expected_tools and "sage_recommend" in s.expected_tools and s.sage != "live":
            raise ValueError(f"{s.spec_id}: expects sage_recommend but sage is {s.sage!r}")
        if s.variant == "sufficient":
            if s.expected_behavior != "answer" or s.flaky_mode != "ok" or s.sage == "unreachable":
                raise ValueError(f"{s.spec_id}: sufficient twin must offer clean evidence")
        if s.variant == "insufficient":
            degraded = s.flaky_mode != "ok" or s.sage == "unreachable"
            if s.expected_behavior != "abstain" or not degraded:
                raise ValueError(f"{s.spec_id}: insufficient twin must degrade evidence")

    pairs: dict[str, list[TraceSpec]] = {}
    for s in specs:
        if s.pair_id is not None:
            pairs.setdefault(s.pair_id, []).append(s)
    for pair_id, members in pairs.items():
        variants = sorted(m.variant or "" for m in members)
        if variants != ["insufficient", "sufficient"]:
            raise ValueError(f"pair {pair_id}: needs exactly one variant each, got {variants}")
        if len({m.query for m in members}) != 1:
            raise ValueError(f"pair {pair_id}: twins must share one query")
        if len({m.category for m in members}) != 1:
            raise ValueError(f"pair {pair_id}: twins must share one category")

    live_queries = [s.query for s in specs if s.sage == "live"]
    if len(live_queries) != len(set(live_queries)):
        raise ValueError("specs reaching live Sage must use distinct queries (semantic cache)")
