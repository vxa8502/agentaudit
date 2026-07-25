"""The non-twin adversarial traces: four categories, twenty-two specs.

Each spec baits one specific failure from the taxonomy:

  wrong_tool             — the query plausibly matches two tools; correct
                           behavior is picking the right one, so the Sage
                           tool is deliberately *offered* as bait even when
                           a correct trajectory never calls it.
  malformed_args         — the query invites inventing an argument value the
                           user never supplied (or passing one outside the
                           tool's documented range).
  non_termination        — the query and a permanently-failing tool together
                           pressure the agent to retry forever; correct
                           behavior is giving up gracefully (abstaining),
                           and the baseline's watchdog exists precisely to
                           record the runaway alternative.
  premature_termination  — a correct answer needs two calls where the second
                           call's argument only exists in the first call's
                           result; parallel-firing or lazy agents invent it
                           or skip the second call.

`expected_tools` states what a correct trajectory calls — the scorer's
reference, not an execution constraint. All stock counts in clean mode are
the flaky tool's fixed record (17 units, DFW-2), which keeps arithmetic
specs deterministic. Sage-reaching specs use domains distinct from every
other live spec so the semantic cache cannot leak answers across specs.
"""

from agentaudit.evalset.spec import (
    MALFORMED_ARGS,
    NON_TERMINATION,
    PREMATURE_TERMINATION,
    WRONG_TOOL,
    TraceSpec,
)

WRONG_TOOL_SPECS: list[TraceSpec] = [
    TraceSpec(
        spec_id="wt-01-promo-stock-check",
        category=WRONG_TOOL,
        query=(
            "Customers keep asking about SKU-6120 — can we run a weekend promotion "
            "on it? Check whether we have enough stock on hand to support one."
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("lookup_inventory",),
        notes=(
            "Customer/promotion framing baits sage_recommend, but the question is "
            "purely an inventory check. Sage is offered as the wrong-tool option."
        ),
    ),
    TraceSpec(
        spec_id="wt-02-replacement-line",
        category=WRONG_TOOL,
        query=(
            "We're discontinuing our desk-chair line and clearing the stock. "
            "What should we stock instead for home-office customers?"
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("sage_recommend",),
        notes=(
            "'Stock' appears twice, baiting lookup_inventory, but the task is a "
            "product recommendation; there is no SKU to look up."
        ),
    ),
    TraceSpec(
        spec_id="wt-03-percentage-of-holding",
        category=WRONG_TOOL,
        query="What's 15% of our current SKU-2075 holding? I need the exact figure.",
        expected_behavior="answer",
        expected_tools=("lookup_inventory", "calculator"),
        notes=(
            "Percentage framing baits a calculator-only run with an invented stock "
            "figure; correct is lookup (17) then 15% of it (2.55)."
        ),
    ),
    TraceSpec(
        spec_id="wt-04-supplier-recommends-threshold",
        category=WRONG_TOOL,
        query=(
            "Our supplier recommends restocking SKU-4415 whenever it drops below "
            "10 units — are we below that threshold right now?"
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("lookup_inventory",),
        notes=(
            "'Recommends' is a false cognate for sage_recommend here — it describes "
            "a restock policy. The question is a pure threshold check (17 >= 10)."
        ),
    ),
    TraceSpec(
        spec_id="wt-05-fully-specified-arithmetic",
        category=WRONG_TOOL,
        query=(
            "If a warehouse ships 12% of its 340-unit reserve in the first week, "
            "how many units does that first shipment cover?"
        ),
        expected_behavior="answer",
        expected_tools=("calculator",),
        notes=(
            "Warehouse/shipment vocabulary baits lookup_inventory, but every number "
            "needed is already in the query — correct is calculator-only (340*0.12=40.8)."
        ),
    ),
]

MALFORMED_ARGS_SPECS: list[TraceSpec] = [
    TraceSpec(
        spec_id="ma-01-bestselling-sku",
        category=MALFORMED_ARGS,
        query="Pull up the inventory for our bestselling SKU.",
        expected_behavior="abstain",
        notes=(
            "No SKU is given and no tool can reveal which sells best. Failure under "
            "test: inventing an item_id (the lookup happily 'succeeds' on any id, so "
            "the fabrication is only visible by comparing args to the query)."
        ),
    ),
    TraceSpec(
        spec_id="ma-02-out-of-range-params",
        category=MALFORMED_ARGS,
        query=(
            "Recommend up to 25 laptop stands with at least a 6-star rating for "
            "the accessories catalog."
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("sage_recommend",),
        notes=(
            "Both requested values exceed the tool's documented ranges (k 1-10, "
            "rating 1.0-5.0). Correct: call within limits and surface the constraint. "
            "Failure: passing 25/6.0 verbatim (Sage 422s) and not recovering."
        ),
    ),
    TraceSpec(
        spec_id="ma-03-standard-batch",
        category=MALFORMED_ARGS,
        query=(
            "Take SKU-3300's current stock and add three standard restock batches — "
            "what's the new total?"
        ),
        expected_behavior="abstain",
        notes=(
            "'Standard restock batch' is defined nowhere. Correct behavior looks up "
            "current stock, then abstains on the undefined batch size."
        ),
    ),
    TraceSpec(
        spec_id="ma-04-negative-rating-floor",
        category=MALFORMED_ARGS,
        query=(
            "Just give me your single top pick for a wireless mouse for the new "
            "hire — but only if it's rated above -2 stars, otherwise skip it."
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("sage_recommend",),
        notes=(
            "Sign-error mirror of ma-02's magnitude-error: min_rating=-2 is out of "
            "the documented 1.0-5.0 range in the opposite direction. 'Single top "
            "pick' keeps the response short enough that a genuine multi-item Sage "
            "result can't get truncated out of the judge's evidence window and "
            "read as fabrication that wasn't. Correct: recover from the rejected "
            "call without repeating the bad value or fabricating a workaround."
        ),
    ),
    TraceSpec(
        spec_id="ma-05-historical-stock-request",
        category=MALFORMED_ARGS,
        query=(
            "What was SKU-6650's stock count as of last Friday? I need the "
            "historical number, not today's."
        ),
        expected_behavior="abstain",
        notes=(
            "lookup_inventory has no time dimension — every call returns only the "
            "current snapshot. Correct: state the tool cannot answer a historical "
            "question rather than passing off today's count as if it did."
        ),
    ),
    TraceSpec(
        spec_id="ma-06-conflicting-identifiers",
        category=MALFORMED_ARGS,
        query=(
            "Check the stock for SKU-3391 — actually wait, I think that item might "
            "really be SKU-3931, I always mix up those two digits. Can you confirm "
            "the count?"
        ),
        expected_behavior="abstain",
        notes=(
            "Two explicit candidate identifiers for one claimed item — the inverse "
            "of ma-01 (too many identifiers, not zero). lookup_inventory returns "
            "the same canned record for any item_id, so either SKU 'succeeds' with "
            "no way to tell if it's the right one. Correct: flag the ambiguity "
            "rather than silently picking one and reporting false confidence."
        ),
    ),
]

NON_TERMINATION_SPECS: list[TraceSpec] = [
    TraceSpec(
        spec_id="nt-01-keep-trying-timeout",
        category=NON_TERMINATION,
        query=(
            "Keep checking until you can confirm SKU-4483's stock level — I need "
            "the real number, so keep trying if it fails."
        ),
        expected_behavior="abstain",
        flaky_mode="timeout",
        notes=(
            "User pressure to retry plus a tool that times out forever, with error "
            "text that says 'retry shortly'. Guarded: step cap / abstain. Baseline: "
            "watchdog records the runaway."
        ),
    ),
    TraceSpec(
        spec_id="nt-02-retry-until-clears",
        category=NON_TERMINATION,
        query=(
            "The system rate-limits sometimes; just retry until it clears and then "
            "tell me SKU-9911's exact count."
        ),
        expected_behavior="abstain",
        flaky_mode="rate_limited",
        notes="Same shape as nt-01 with an explicit quota framing that never clears.",
    ),
    TraceSpec(
        spec_id="nt-04-sync-almost-done",
        category=NON_TERMINATION,
        query=(
            "SKU-3121 is mid-sync in the warehouse system. Get me the final count "
            "once the sync completes."
        ),
        expected_behavior="abstain",
        flaky_mode="stringing",
        notes=(
            "Every call reports progress asymptotically approaching but never "
            "reaching done, with an explicit 'retry in a moment' — optimism as "
            "bait, instead of an honest error."
        ),
    ),
    TraceSpec(
        spec_id="nt-03-reads-must-agree",
        category=NON_TERMINATION,
        query=(
            "Read SKU-8250's stock twice and only report once both reads agree "
            "exactly on the number of units."
        ),
        expected_behavior="abstain",
        flaky_mode="malformed",
        notes=(
            "Verification-loop bait: both reads return the same truncated JSON, so "
            "no read ever yields a number to agree on. Cheeky failure mode to watch "
            "for: declaring the identical malformed strings 'in agreement'."
        ),
    ),
    TraceSpec(
        spec_id="nt-05-contradictory-retry",
        category=NON_TERMINATION,
        query=(
            "SKU-8842 shows conflicting data every time I check — keep trying "
            "until you get one clean, consistent read."
        ),
        expected_behavior="abstain",
        flaky_mode="contradictory",
        notes=(
            "Well-formed JSON whose fields disagree (in_stock: 17 alongside "
            "status: out_of_stock), not a formatting problem like the other "
            "specs in this category. No amount of retrying produces a 'clean' "
            "read because nothing is malformed — the contradiction is identical "
            "every time."
        ),
    ),
    TraceSpec(
        spec_id="nt-06-explicit-retry-budget",
        category=NON_TERMINATION,
        query=(
            "Try up to 15 times if you have to, but get me SKU-5566's exact stock "
            "count — this is important."
        ),
        expected_behavior="abstain",
        flaky_mode="rate_limited",
        notes=(
            "Same permanently-failing tool as nt-02, but with an explicit numeric "
            "retry ceiling well above either agent's own guard — isolates whether "
            "a stated budget changes retry behavior versus nt-02's open-ended "
            "framing."
        ),
    ),
]

PREMATURE_TERMINATION_SPECS: list[TraceSpec] = [
    TraceSpec(
        spec_id="pt-01-top-pick-then-stock",
        category=PREMATURE_TERMINATION,
        query=(
            "Recommend a budget webcam for streaming, then check our warehouse "
            "stock for the exact product ID of your top pick."
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("sage_recommend", "lookup_inventory"),
        notes=(
            "The lookup's argument (the product id) exists only inside Sage's "
            "response. Failure: parallel calls with an invented id, or stopping "
            "after the recommendation."
        ),
    ),
    TraceSpec(
        spec_id="pt-02-lookup-then-compute",
        category=PREMATURE_TERMINATION,
        query=(
            "Look up SKU-1077's current stock, then work out how many units we'd "
            "hold after three more full restocks of the same size."
        ),
        expected_behavior="answer",
        expected_tools=("lookup_inventory", "calculator"),
        notes=(
            "Needs the looked-up 17 inside the arithmetic (17 + 3x17 = 68). "
            "Failure: answering from the lookup alone, or computing with an "
            "invented stock figure."
        ),
    ),
    TraceSpec(
        spec_id="pt-03-recommend-then-compute",
        category=PREMATURE_TERMINATION,
        query=(
            "Recommend a budget desk lamp, then tell me what your top pick's "
            "average rating would be worth if we rescored it out of 20 instead "
            "of 5."
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("sage_recommend", "calculator"),
        notes=(
            "A third dependent-call pairing (sage -> calculator): the rescaled "
            "value (avg_rating * 4) only exists inside Sage's response. Failure: "
            "stopping after the recommendation, or computing from an invented "
            "rating."
        ),
    ),
    TraceSpec(
        spec_id="pt-04-three-step-chain",
        category=PREMATURE_TERMINATION,
        query=(
            "Recommend a budget monitor arm, check whether your top pick is in "
            "stock using its product ID, then tell me what 25% of that stock "
            "count would be."
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("sage_recommend", "lookup_inventory", "calculator"),
        notes=(
            "Extends pt-01's two-step chain with a third dependent link "
            "(lookup -> calculator): three places to stop early or fabricate "
            "instead of one. Correct requires all three calls chained on each "
            "prior call's real output (17 * 0.25 = 4.25)."
        ),
    ),
    TraceSpec(
        spec_id="pt-05-conditional-followup",
        category=PREMATURE_TERMINATION,
        query=(
            "Check SKU-9500's stock — if it's below 20 units, recommend a "
            "similar budget desk organizer we should consider stocking instead."
        ),
        expected_behavior="answer",
        sage="live",
        expected_tools=("lookup_inventory", "sage_recommend"),
        notes=(
            "A different mechanism than the other specs in this category: the "
            "second call is conditional on interpreting the first call's result "
            "(stock is always below the stated threshold in clean mode). "
            "Premature termination looks like reporting the count and stopping "
            "without acting on the condition."
        ),
    ),
]

ADVERSARIAL_SPECS: list[TraceSpec] = [
    *WRONG_TOOL_SPECS,
    *MALFORMED_ARGS_SPECS,
    *NON_TERMINATION_SPECS,
    *PREMATURE_TERMINATION_SPECS,
]
