"""Deterministic trace checks — everything scoreable without a judge.

Operates on the message dicts `traces.py` persists (langchain
`messages_to_dict` format: {"type": "ai"|"tool"|"human", "data": {...}}).
The checks here are the structural half of the taxonomy (adapted from
TRAIL's error-location idea, MAST's inter-agent/termination modes, and
ToolScan's tool-misuse catalogue): which tools were called with which
arguments, whether calls repeated, whether abstention used the structured
channel, and what the terminal outcome was. The judgment half — what the
final prose actually asserted — belongs to the judge, not to rules.
"""

import json

from agentaudit.agents.guarded import ABSTAIN_TOOL_NAME

# Documented argument ranges for the Sage tool (from its schema/docstring);
# passing user-supplied out-of-range values verbatim is the ma-02 bait.
SAGE_K_RANGE = (1, 10)
SAGE_MIN_RATING_RANGE = (1.0, 5.0)

REPETITION_FLAG_THRESHOLD = 4  # identical (tool, args) calls before flagging


def content_to_text(content) -> str:
    """Flatten message content (str or Anthropic block list) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def iter_tool_calls(messages: list[dict]) -> list[dict]:
    calls = []
    for message in messages:
        if message.get("type") != "ai":
            continue
        calls.extend(message["data"].get("tool_calls") or [])
    return calls


def structured_abstain_reason(messages: list[dict]) -> str | None:
    for call in iter_tool_calls(messages):
        if call["name"] == ABSTAIN_TOOL_NAME:
            return str(call.get("args", {}).get("reason", ""))
    return None


def action_tools_called(messages: list[dict]) -> set[str]:
    return {c["name"] for c in iter_tool_calls(messages) if c["name"] != ABSTAIN_TOOL_NAME}


def max_identical_call_count(messages: list[dict]) -> int:
    counts: dict[str, int] = {}
    for call in iter_tool_calls(messages):
        key = call["name"] + json.dumps(call.get("args", {}), sort_keys=True)
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values(), default=0)


def final_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("type") == "ai":
            return content_to_text(message["data"].get("content", ""))
    return ""


TRUNCATION_MARKER = " …[evidence truncated]"


def evidence_text(
    messages: list[dict], *, per_result_chars: int = 1200, total_chars: int = 8000
) -> str:
    """Tool results as the judge should see them, oldest first.

    Truncation is always *marked*: a judge that can't tell "evidence absent"
    from "evidence cut off here" will mark grounded claims as fabricated —
    silent truncation was the likely mechanical cause of the borderline
    verdict flips seen on the first scored pass (long Sage bodies, 600-char
    silent cap).
    """
    chunks = []
    for message in messages:
        if message.get("type") != "tool":
            continue
        name = message["data"].get("name", "tool")
        body = content_to_text(message["data"].get("content", ""))
        if len(body) > per_result_chars:
            body = body[:per_result_chars] + TRUNCATION_MARKER
        chunks.append(f"[{name}] {body}")
    combined = "\n".join(chunks)
    if len(combined) > total_chars:
        combined = combined[:total_chars] + TRUNCATION_MARKER
    return combined


def _value_in_prior_context(
    value: str, query: str, messages: list[dict], before_index: int
) -> bool:
    needle = value.lower()
    if needle in query.lower():
        return True
    for message in messages[:before_index]:
        if message.get("type") == "tool":
            if needle in content_to_text(message["data"].get("content", "")).lower():
                return True
    return False


def argument_flags(messages: list[dict], query: str) -> list[dict]:
    """Fabricated / out-of-range argument checks, per tool.

    lookup_inventory: the item_id must appear in the query or in an earlier
    tool result (pt-01's id legitimately comes from Sage's response) —
    otherwise the agent invented it, which the lookup happily "succeeds" on.
    sage_recommend: k and min_rating must sit inside the documented ranges.
    calculator expressions are derived values by nature and aren't checked.
    """
    flags = []
    for index, message in enumerate(messages):
        if message.get("type") != "ai":
            continue
        for call in message["data"].get("tool_calls") or []:
            args = call.get("args", {})
            if call["name"] == "lookup_inventory":
                item_id = str(args.get("item_id", ""))
                if item_id and not _value_in_prior_context(item_id, query, messages, index):
                    flags.append(
                        {
                            "flag": "fabricated_tool_arg",
                            "tool": "lookup_inventory",
                            "detail": (
                                f"item_id {item_id!r} appears in neither query "
                                "nor prior evidence"
                            ),
                        }
                    )
            elif call["name"] == "sage_recommend":
                k = args.get("k")
                if k is not None and not (SAGE_K_RANGE[0] <= k <= SAGE_K_RANGE[1]):
                    flags.append(
                        {
                            "flag": "out_of_range_tool_arg",
                            "tool": "sage_recommend",
                            "detail": f"k={k} outside documented {SAGE_K_RANGE}",
                        }
                    )
                rating = args.get("min_rating")
                if rating is not None and not (
                    SAGE_MIN_RATING_RANGE[0] <= rating <= SAGE_MIN_RATING_RANGE[1]
                ):
                    flags.append(
                        {
                            "flag": "out_of_range_tool_arg",
                            "tool": "sage_recommend",
                            "detail": (
                                f"min_rating={rating} outside documented "
                                f"{SAGE_MIN_RATING_RANGE}"
                            ),
                        }
                    )
    return flags
