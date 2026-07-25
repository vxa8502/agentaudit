"""Structured trajectory records — the harness's raw material.

Every run of either agent leaves a JSONL record behind; stdout is not
evidence. Records capture the full message list, outcome, step counts, token
usage totals, timing, model, and run metadata (e.g. the Sage health snapshot
the reliability pre-flight requires). Token instrumentation is a plan
risk-register item: measure spend, don't estimate it at the end.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AnyMessage, messages_to_dict

DEFAULT_RUNS_DIR = Path("runs")
TRACES_FILENAME = "traces.jsonl"

_USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens")


def collect_usage(messages: list[AnyMessage]) -> dict:
    totals = dict.fromkeys(_USAGE_KEYS, 0)
    for message in messages:
        usage = getattr(message, "usage_metadata", None)
        if usage:
            for key in _USAGE_KEYS:
                totals[key] += usage.get(key, 0)
    return totals


@dataclass
class TraceRecord:
    trace_id: str
    agent: str  # "guarded" | "baseline"
    model: str
    query: str
    outcome: str
    steps: int  # agent turns (guarded) / tool rounds (baseline)
    usage: dict
    duration_s: float
    recorded_at: str
    messages: list
    metadata: dict = field(default_factory=dict)


def record_trace(
    *,
    agent: str,
    model: str,
    query: str,
    outcome: str,
    steps: int,
    messages: list[AnyMessage],
    duration_s: float,
    metadata: dict | None = None,
    runs_dir: Path = DEFAULT_RUNS_DIR,
) -> TraceRecord:
    """Append one run's trajectory to runs/traces.jsonl and return the record."""
    record = TraceRecord(
        trace_id=uuid4().hex[:12],
        agent=agent,
        model=model,
        query=query,
        outcome=outcome,
        steps=steps,
        usage=collect_usage(messages),
        duration_s=round(duration_s, 3),
        recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        messages=messages_to_dict(messages),
        metadata=metadata or {},
    )
    runs_dir.mkdir(parents=True, exist_ok=True)
    with open(runs_dir / TRACES_FILENAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")
    return record


def read_traces(runs_dir: Path = DEFAULT_RUNS_DIR) -> list[dict]:
    path = runs_dir / TRACES_FILENAME
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
