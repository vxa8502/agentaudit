"""Cohen's kappa for binary rater agreement — the cross-check math.

Plain function, no new dependency (scikit-learn would be a heavy add for one
formula): given paired binary verdicts from two raters (this project's own
scorer vs. an independently-configured `agentevals` judge), computes
observed agreement corrected for chance agreement. Kept separate from
`score.py` since it's pure statistics with no dependency on trace shape.
"""

from dataclasses import dataclass


@dataclass
class KappaResult:
    n: int
    observed_agreement: float
    expected_agreement: float
    kappa: float


def cohens_kappa(pairs: list[tuple[bool, bool]]) -> KappaResult:
    """Cohen's kappa over paired boolean verdicts (rater_a, rater_b)."""
    n = len(pairs)
    if n == 0:
        raise ValueError("cohens_kappa requires at least one pair")

    both_true = sum(1 for a, b in pairs if a and b)
    both_false = sum(1 for a, b in pairs if not a and not b)
    a_true = sum(1 for a, _ in pairs if a)
    b_true = sum(1 for _, b in pairs if b)

    p_observed = (both_true + both_false) / n
    p_expected = (a_true / n) * (b_true / n) + (1 - a_true / n) * (1 - b_true / n)

    if p_expected == 1.0:
        # p_expected reaches 1.0 only when both raters are unanimous AND
        # unanimous on the *same* label (all True or all False) — which
        # algebraically forces p_observed to 1.0 too, since every pair is
        # then (True, True) or (False, False). Chance-correction (0/0) is
        # undefined here, but there is no actual disagreement to correct
        # for, so perfect agreement is the only reachable case.
        kappa = 1.0
    else:
        kappa = (p_observed - p_expected) / (1 - p_expected)

    return KappaResult(
        n=n,
        observed_agreement=round(p_observed, 3),
        expected_agreement=round(p_expected, 3),
        kappa=round(kappa, 3),
    )
