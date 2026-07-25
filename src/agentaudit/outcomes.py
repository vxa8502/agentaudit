"""Unified outcome vocabulary for both agents and the trace scorer.

One enum across the guarded agent, the baseline, and (later) the taxonomy
scorer — so comparison tables never need a translation layer.
"""

from typing import Literal

ANSWERED = "answered"
ABSTAINED = "abstained"
STEP_CAP = "step_cap"          # guarded agent's MAX_STEPS edge fired
NON_TERMINATION = "non_termination"  # baseline never stopped; harness watchdog killed it

Outcome = Literal["answered", "abstained", "step_cap", "non_termination"]
