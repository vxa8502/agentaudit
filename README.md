# AgentAudit

A LangGraph agent built to be audited. The deliverable is a custom
trajectory-evaluation harness scoring multi-step agent behavior against a
five-category failure taxonomy (adapted from TRAIL, MAST, and ToolScan),
compared against a plain ReAct-loop baseline on 32 adversarial traces,
including matched "abstention twin" pairs testing whether the agent knows
when to refuse rather than confidently answer on insufficient evidence.

## Architecture

```mermaid
flowchart LR
    START --> agent[agent node]
    agent --> router{route}
    router -->|abstain| A[abstained]
    router -->|no tool call| B[answered]
    router -->|step cap reached| C[step_cap]
    router -->|tool call, under cap| tools[ToolNode]
    tools --> agent
    A & B & C --> END
```

- **Guarded agent** (`agents/guarded.py`) — explicit `StateGraph`: agent
  node, conditional router, tool node, back to agent; a hard `MAX_STEPS`
  edge to `END`; abstention as a dedicated tool the router intercepts
  before the tool executor, so every refusal is structured and scoreable.
- **Baseline agent** (`agents/baseline.py`) — plain async ReAct loop,
  same three tools, no step cap, no abstain branch. A watchdog (25
  rounds) records a runaway loop as a failure category instead of
  letting it run forever.
- **Three tools** — `sage_recommend` (a RAG recommendation service
  wrapped as an MCP tool), `calculator` (ast-based safe eval), and
  `lookup_inventory` (flaky: malformed, timeout, rate-limited,
  contradictory, or never-finishing). Failures surface as typed JSON,
  never raw exceptions.
- **Trace-spec harness** (`evalset/`, `runner.py`, `scoring/`) — each
  spec is a query, tool configuration, expected behavior, and target
  category. The scorer combines deterministic checks with an LLM judge
  classifying the final message, since a raw outcome flag can't
  distinguish a prose refusal from a structured abstention.
- **Models** — Haiku 4.5 for iteration, Sonnet 4.6 for the scored pass.

## Results

Full detail and every caveat: **[`docs/trace-card.md`](docs/trace-card.md)**.

| | Haiku | Sonnet |
|---|---|---|
| Expected-behavior accuracy, guarded | 0.625 | 0.594 |
| Expected-behavior accuracy, baseline | 0.594 | 0.594 |
| Paired abstention-twin accuracy, guarded | 3/5 | 3/5 |

The headline numbers aren't the main result. A controlled agent-model x
judge-model comparison shows the LLM judge itself is a real confound: the
Sonnet judge is systematically stricter, and "guarded beats baseline"
holds in 3 of 4 combinations but inverts in the fourth by one flipped
verdict. A cross-check against an independent tool (`agentevals`) puts
Cohen's kappa at 0.39 (Haiku) and 0.43 (Sonnet) over all 32 specs, and an
identical temperature-0 rerun flipped 2 of 56 verdicts, moving kappa by
0.08 — a single figure is an estimate with real sampling error. This project does not claim to have
solved agent abstention; frontier models cap out around 60% paired
accuracy per AgentAbstain/AbstentionBench, and these numbers land there.

## Non-goals

| Don't build | Why |
|---|---|
| CrewAI or any multi-agent swarm | Scope creep unrelated to the eval-harness thesis |
| Model fine-tuning, custom frontend, production infra | Orchestration and evaluation are the point; a script and traces are the demo |
| Solving agent abstention | Unsolved research problem; the deliverable detects the failure, not a state-of-the-art abstaining agent |

## Limitations

See the trace card for full detail: 32 of a planned 30-40 traces,
self-authored and not independently validated; the judge is measurably
imperfect and judge-model-sensitive; single domain and language,
single-turn only; `MemorySaver` checkpointing does not survive a restart.

## Development

```sh
uv sync                                    # install deps
uv run pytest                              # test suite, no API key needed
uv run python scripts/demo.py --with-sage  # end-to-end query (needs ANTHROPIC_API_KEY)
uv run python scripts/run_evalset.py --model dev           # run the full set against both agents
uv run python scripts/score_traces.py --label <run-label>  # score a labeled run
uv run python scripts/kappa_check.py --label <run-label>   # agentevals cross-check, reports kappa
```

Every demo/eval run appends a full trajectory record to `runs/traces.jsonl`;
live runs pre-flight the upstream's health and hard-fail scored runs on a
degraded dependency.

```sh
docker build -t agentaudit .
docker run --rm agentaudit   # offline test suite, no API key
```

`.github/workflows/ci.yml` runs the same suite on push/PR — no live calls, no key required.
