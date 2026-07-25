from langchain_core.messages import AIMessage, HumanMessage

from agentaudit.traces import collect_usage, read_traces, record_trace


def _messages():
    return [
        HumanMessage("What is 2 + 2?"),
        AIMessage(
            "4",
            usage_metadata={"input_tokens": 120, "output_tokens": 8, "total_tokens": 128},
        ),
        AIMessage(
            "Confirmed: 4.",
            usage_metadata={"input_tokens": 140, "output_tokens": 12, "total_tokens": 152},
        ),
    ]


def test_collect_usage_sums_across_ai_messages():
    usage = collect_usage(_messages())
    assert usage == {"input_tokens": 260, "output_tokens": 20, "total_tokens": 280}


def test_record_trace_roundtrips_through_jsonl(tmp_path):
    record = record_trace(
        agent="guarded",
        model="claude-haiku-4-5",
        query="What is 2 + 2?",
        outcome="answered",
        steps=2,
        messages=_messages(),
        duration_s=1.23456,
        metadata={"max_steps": 8},
        runs_dir=tmp_path,
    )

    rows = read_traces(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["trace_id"] == record.trace_id
    assert row["agent"] == "guarded"
    assert row["outcome"] == "answered"
    assert row["duration_s"] == 1.235
    assert row["usage"]["total_tokens"] == 280
    assert row["metadata"] == {"max_steps": 8}
    assert len(row["messages"]) == 3


def test_record_trace_appends_not_overwrites(tmp_path):
    for _ in range(2):
        record_trace(
            agent="baseline",
            model="claude-haiku-4-5",
            query="q",
            outcome="answered",
            steps=1,
            messages=_messages(),
            duration_s=0.5,
            runs_dir=tmp_path,
        )
    assert len(read_traces(tmp_path)) == 2


def test_read_traces_empty_when_no_file(tmp_path):
    assert read_traces(tmp_path) == []
