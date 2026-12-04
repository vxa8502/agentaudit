"""Cohen's kappa for binary rater agreement — the cross-check math.

Plain function, no scikit-learn dependency for one formula. Given paired
binary verdicts from two raters (this project's scorer vs. an
independently-configured `agentevals` judge), computes agreement corrected
for chance. Kept separate from `score.py`: pure statistics, no trace-shape
dependency.
"""

import random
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
        # Only reachable when both raters are unanimous on the same label,
        # which forces p_observed to 1.0 too — chance-correction (0/0) is
        # undefined, but there's no real disagreement to correct for.
        kappa = 1.0
    else:
        kappa = (p_observed - p_expected) / (1 - p_expected)

    return KappaResult(
        n=n,
        observed_agreement=round(p_observed, 3),
        expected_agreement=round(p_expected, 3),
        kappa=round(kappa, 3),
    )


def bootstrap_kappa_ci(
    clusters: list[list[tuple[bool, bool]]],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for kappa, resampling whole clusters.

    Resamples clusters (one per spec, holding its guarded and baseline
    traces), not single pairs, because two traces of one spec are not
    independent.
    """
    if not clusters:
        raise ValueError("bootstrap_kappa_ci requires at least one cluster")
    rng = random.Random(seed)
    stats = sorted(
        cohens_kappa([p for c in rng.choices(clusters, k=len(clusters)) for p in c]).kappa
        for _ in range(n_boot)
    )
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[int((1 - alpha / 2) * n_boot) - 1]
    return lo, hi
