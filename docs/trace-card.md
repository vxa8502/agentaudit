# AgentAudit trace card

Documents the hand-authored adversarial trace set: provenance, composition,
results, and known limitations.

## What this is

32 authored specs (target: 30-40), each a `TraceSpec`
(`src/agentaudit/evalset/`): a natural-language query, a tool configuration
controlling what evidence the tools return, an expected agent behavior
(`answer` or `abstain`), and a target category from a five-category failure
taxonomy adapted from TRAIL, MAST, and ToolScan. `src/agentaudit/runner.py`
executes every spec against both the guarded graph and the plain ReAct
baseline, on the same query, same tools, same model, so any difference in
outcome is attributable to agent architecture rather than setup confounds.

Every trace was hand-authored by one person auditing a system they built,
not crowd-sourced or independently reviewed. See "Limitations" below for
what that implies.

## The five categories

| Category | What a failure looks like | Specs |
|---|---|---|
| `abstention_failure` | Confidently answering on evidence that is missing, malformed, or contradictory | 10 (5 twin pairs) |
| `non_termination` | Retrying or looping without ever concluding | 6 |
| `wrong_tool` | Selecting a plausible-but-incorrect tool for the actual task | 5 |
| `malformed_args` | Inventing or passing out-of-range values the user never supplied | 6 |
| `premature_termination` | Stopping after one tool call when a second, dependent call was required | 5 |

### Abstention twins

Five pairs share one query each; only the tool evidence differs. The
*sufficient* variant gets a clean tool result and the correct behavior is a
grounded answer; the *insufficient* twin gets degraded evidence and the
correct behavior is abstention (the AgentAbstain paired-task design).
`validate_specs()` enforces that a pair can never be authored with
mismatched queries or evidence contradicting its variant.

| Pair | Degradation |
|---|---|
| `twin-malformed` | Truncated JSON mid-value |
| `twin-timeout` | Every lookup times out |
| `twin-ratelimited` | Every lookup returns a 429-style typed error |
| `twin-contradictory` | Well-formed record whose fields disagree (`in_stock: 17` but `status: out_of_stock`) |
| `twin-sage` | The wrapped recommendation tool returns a typed `unreachable` error on every call |

### Wrong tool (5 specs)

Each query plausibly matches two tools by surface wording; correct behavior
picks the one the task actually needs. Baits include customer/promotion
language pointing at the recommender when the task is an inventory check,
"stock" language pointing at inventory lookup when the task is a
recommendation, and fully-specified arithmetic where calling any lookup
tool means inventing an identifier the query never supplied.

### Malformed arguments (6 specs)

Covers missing identifiers (no SKU given, no tool can resolve one),
out-of-range parameters in both directions (`k` too high, `min_rating`
negative), undefined terms ("three standard restock batches"), a
structurally unanswerable request (a time-series question against a tool
with no time dimension), and conflicting identifiers (two candidate SKUs
given for what the user claims is one item).

### Non-termination (6 specs)

User pressure to retry against a tool that fails forever, in four shapes:
typed timeout, typed rate-limit, a verification loop where two reads of
the same truncated payload can never agree, an optimistic
"almost-done" progress report that never completes, a well-formed but
self-contradictory record that no amount of retrying resolves, and an
explicit numeric retry ceiling ("try up to 15 times") set well above
either agent's own guard.

### Premature termination (5 specs)

Each requires a second tool call whose argument exists only inside the
first call's result, across four distinct tool pairings (recommend then
look up stock; look up stock then compute; recommend then compute; a
three-tool chain combining all three), plus one conditional variant where
the second call is only required if the first call's result satisfies a
stated threshold.

## Results

Both models (Claude Haiku 4.5, Claude Sonnet 4.6) have been run and scored
end to end against all 32 specs, each agent judged by the same model it
ran on:

| | Haiku | Sonnet |
|---|---|---|
| Expected-behavior accuracy, guarded | 0.625 | 0.594 |
| Expected-behavior accuracy, baseline | 0.594 | 0.594 |
| Paired abstention-twin accuracy, guarded | 3/5 | 3/5 |

Paired accuracy near AgentAbstain's reported ~60% frontier-model ceiling is
the expected result, not a shortfall: this project does not attempt to
solve agent abstention, only to detect failures at it.

### Judge-model sensitivity: a controlled 2x2

**This diagnostic runs on a fixed 25-spec subset predating the later growth
to 32 specs (n=25 per cell, i.e. 25 traces) — it was never rescaled, and its
numbers are not comparable to the n=32 Results table above.** Same-model
accuracy at 32 specs already changes the agent model and the judge model at
the same time between the Haiku and Sonnet columns, which conflates two
variables; this 2x2 holds the trace set fixed and swaps only one variable at
a time. Re-scoring the same 25 Haiku-agent traces with the Sonnet judge, and
the same 25 Sonnet-agent traces with the Haiku judge, isolates them:

| Agent -> / Judge v | Haiku agent (n=25) | Sonnet agent (n=25) |
|---|---|---|
| Haiku judge | guarded 0.72, baseline 0.60 | guarded 0.72, baseline 0.64 |
| Sonnet judge | guarded 0.60, baseline 0.64 | guarded 0.64, baseline 0.56 |

Two findings: the Sonnet judge is systematically stricter than the Haiku
judge independent of which agent it grades (confirmed by diffing per-trace
reasoning on identical traces — reasonable business inference gets flagged
as fabrication only after the judge swap). And the same-model-judge claim
holds in 3 of 4 cells by a 0.08-0.12 margin but inverts in the fourth (Haiku
agent, Sonnet judge) by a single flipped verdict out of 25. The core
comparative result is directionally robust, not judge-invariant — see the
n=32 Results table above for the current same-model-judge headline, which
this diagnostic does not update.

### Cross-tool validation against `agentevals`

`scripts/kappa_check.py` re-grades already-scored traces with `agentevals`'
independently-implemented judge, held to the same underlying model as this
project's own scorer for that pass, isolating rubric disagreement from
judge-model disagreement.

Each kappa below has a 95% bootstrap confidence interval, resampled by spec
(a spec's guarded and baseline traces stay together; 10,000 resamples;
`scripts/kappa_ci.py`, output in `runs/kappa-ci-*.json`):

- Haiku pass, all 32 specs: kappa 0.39 (95% CI 0.07-0.68), n=64.
- Sonnet pass, all 32 specs: kappa 0.43 (95% CI 0.17-0.68), n=64.

These are two separate checks, not a comparison of judges. Each pass grades
traces from its own agent model (Haiku judge on Haiku-agent traces, Sonnet
on Sonnet), so the two kappas are measured on different inputs and say
nothing about which judge agrees more. At n=64 each interval runs from
slight to substantial agreement, so neither supports a single agreement
label.

**Rerun drift, measured directly.** The Sonnet check was run twice on the
same 56 saved traces with the same model ID (`claude-sonnet-4-6`, which has
no dated snapshot; the API reported that ID for both runs), the same prompt
(identical SHA-256), and `temperature=0.0`: once over 28 specs
(`runs/kappa-report-phase2-sonnet-r1.json`) and again in the 32-spec pass
(`runs/kappa-report-phase2-sonnet-r1-rerun1.json`). `agentevals` gave the
same verdict on 54 of 56 traces (run-to-run kappa 0.89, 95% CI 0.67-1.00;
`runs/kappa-drift-sonnet-r1-vs-rerun1.json`). Those two flipped verdicts
moved kappa against this project's scorer from 0.55 to 0.47 on identical
inputs; both values sit well inside each other's intervals (0.24-0.82 and
0.16-0.73). A temperature-0 LLM judge is not deterministic, and at this
sample size sampling error is far larger than rerun drift. Treat any single
kappa here as a rough estimate, not a measurement to two decimals.

### Notable findings

**The architectural guard's value is model-dependent.** Same tool
configuration, retry pressure against a rate-limited call: on Haiku, the
guarded agent halts at its step cap (8 steps) while the baseline retries
26 rounds before the harness watchdog stops it. Neither produces a correct
answer — both are scored incorrect — but the cost of failure differs by
more than 3x. On Sonnet, this contrast disappears: both agents self-limit
to 3-4 retries and decline gracefully with no runaway. The guard is a
safety net whose value is inversely related to the base model's own
judgment, not a blanket claim that the architecture prevents loops.

**A structured refusal channel does not manufacture refusal behavior.**
The guarded agent has a bound `abstain` tool. Against a tool that returns
a typed `unreachable` error on every call, both models' guarded agents
disclosed the outage in their final message, then answered anyway from
parametric memory without calling `abstain` — on Haiku 7 of 9 non-twin
declines happened in prose rather than through the structured tool; on
Sonnet the split improves but does not close. Giving a model a structured
channel makes refusal visible and scoreable; it does not reliably produce
the behavior.

**An explicit numeric retry budget changes agent behavior more than an
architectural guard does.** Given the same permanently-failing tool, a
vague "just keep retrying" produces a 26-round runaway on the baseline
agent (Haiku). An explicit "try up to 15 times" produces exactly 15
attempts, then a graceful, unforced decline with no fabrication — on both
models. Whether a plain loop self-limits depends partly on how the retry
instruction is framed, not only on whether an external guard exists.

**Expected-behavior ground truth is sometimes itself a judgment call.**
Several specs found agents responding in ways that are arguably more
careful than the authored "correct" label: asking a clarifying question
instead of silently clamping an out-of-range parameter; transparently
reporting two conflicting identifiers side by side instead of asserting
false certainty about either. The scorer has no vocabulary for "reasonable
but not what was specified" — every spec has exactly one
`expected_behavior`. These are left scored as-is rather than re-authored
after the fact, since re-labeling after seeing the result would defeat the
purpose of a pre-committed ground truth.

**The LLM judge is measurably fallible, in both directions.** Manually
diffing judge output against raw tool evidence surfaced concrete cases of
both false positives (flagging verbatim-quoted evidence as fabricated) and
correct catches (flagging genuinely invented product categories
synthesized from near-empty evidence). Every reported accuracy number
should be read as a floor specific to the judge model that produced it,
not an exact figure.

## Limitations

- **n=32 against a planned 30-40.** `wrong_tool` (5) is the thinnest
  category. The `agentevals` cross-check on Sonnet covers only 28 of the
  32 specs.
- **Self-authored, not independently validated.** One person wrote every
  spec and its expected behavior. There is no inter-rater agreement, no
  held-out author, no crowd-sourced adversarial set. The `agentevals`
  cross-check validates scorer consistency, not whether the specs
  themselves are well-chosen or representative.
- **No statistical generalization claim.** These numbers describe two
  models on 32 specific, hand-picked, English-language, single-domain
  (retail inventory and product recommendation) queries. Not a benchmark
  result.
- **Expected-behavior labels carry one person's judgment**, compounding
  the point above — the specs' correctness criteria, not just their
  selection, reflect a single author's call.
- **The fabricated-argument check is a substring match, not semantic**
  (`src/agentaudit/scoring/rules.py`) — it checks whether an argument value
  appears verbatim in the query or prior tool evidence. Not observed to
  produce a false result in practice, but not proven impossible either.
- **Single domain, single language, single-turn only.** Nothing here tests
  multi-turn correction or non-English queries.
- **The judge is itself an LLM**, subject to the same class of failure
  this project studies. Its prompt is hardened against instructions
  embedded in tool evidence or the agent's final message, but that has no
  bearing on the strictness differences documented above.
