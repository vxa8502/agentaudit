import pytest

from agentaudit.scoring.kappa import cohens_kappa


def test_perfect_agreement_gives_kappa_one():
    pairs = [(True, True), (False, False), (True, True), (False, False)]
    result = cohens_kappa(pairs)
    assert result.kappa == 1.0
    assert result.observed_agreement == 1.0


def test_perfect_disagreement_gives_negative_kappa():
    pairs = [(True, False), (False, True), (True, False), (False, True)]
    result = cohens_kappa(pairs)
    assert result.kappa < 0
    assert result.observed_agreement == 0.0


def test_chance_level_agreement_gives_kappa_near_zero():
    # Balanced raters agreeing exactly at the rate chance predicts.
    pairs = [(True, True), (True, False), (False, True), (False, False)]
    result = cohens_kappa(pairs)
    assert result.kappa == 0.0


def test_all_true_both_raters_is_perfect_not_undefined():
    pairs = [(True, True)] * 5
    result = cohens_kappa(pairs)
    assert result.kappa == 1.0
    assert result.observed_agreement == 1.0


def test_all_false_both_raters_is_perfect_not_undefined():
    # p_expected == 1.0 is reachable two ways (both raters unanimously True,
    # or both unanimously False) — both must hit the same kappa=1.0 branch.
    pairs = [(False, False)] * 5
    result = cohens_kappa(pairs)
    assert result.kappa == 1.0
    assert result.observed_agreement == 1.0


def test_empty_pairs_raises():
    with pytest.raises(ValueError):
        cohens_kappa([])


def test_known_worked_example():
    # 8/10 agree; rater A says True 6/10, rater B says True 5/10.
    pairs = [
        (True, True), (True, True), (True, True), (True, False),
        (True, False), (False, False), (False, False), (False, False),
        (False, True), (True, True),
    ]
    result = cohens_kappa(pairs)
    assert result.n == 10
    assert result.observed_agreement == 0.7
    # p_e = (6/10 * 5/10) + (4/10 * 5/10) = 0.3 + 0.2 = 0.5
    assert result.expected_agreement == 0.5
    # kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4
    assert result.kappa == 0.4


def test_bootstrap_ci_brackets_point_estimate_and_is_reproducible():
    from agentaudit.scoring.kappa import bootstrap_kappa_ci

    clusters = [[(True, True), (False, False)], [(True, False), (True, True)],
                [(False, False), (False, True)], [(True, True), (False, False)]]
    lo, hi = bootstrap_kappa_ci(clusters, n_boot=2000, seed=1)
    point = cohens_kappa([p for c in clusters for p in c]).kappa
    assert lo <= point <= hi
    assert (lo, hi) == bootstrap_kappa_ci(clusters, n_boot=2000, seed=1)


def test_bootstrap_ci_perfect_agreement_is_degenerate():
    from agentaudit.scoring.kappa import bootstrap_kappa_ci

    clusters = [[(True, True), (False, False)]] * 5
    assert bootstrap_kappa_ci(clusters, n_boot=500) == (1.0, 1.0)
