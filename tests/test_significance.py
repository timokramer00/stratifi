import numpy as np
import pytest

from stratifi.significance import (
    block_bootstrap,
    bonferroni,
    deflated_sharpe,
    expected_best_sharpe,
    probabilistic_sharpe,
    t_test,
)


def noise(seed=0, days=1000):
    values = np.random.default_rng(seed).normal(0, 0.01, days)
    return (values - values.mean()) / values.std(ddof=1) * 0.01


def test_t_matches_hand_calculation():
    # Mean 0.001, standard deviation 0.01 and 1000 days: 0.1 * sqrt(1000).
    t, p_value = t_test(noise() + 0.001)
    assert t == pytest.approx(3.1623, abs=1e-4)
    assert p_value == pytest.approx(0.00078, abs=1e-5)


def test_t_is_sharpe_times_root_years():
    excess = noise(days=2520) + 0.01 * 0.5 / 252**0.5  # Annual Sharpe 0.5, 10 years.
    assert t_test(excess)[0] == pytest.approx(0.5 * 10**0.5)


def test_results_identical_to_the_benchmark_are_no_evidence():
    assert t_test(np.zeros(100)) == (0.0, 1.0)
    assert block_bootstrap(np.zeros(100), np.random.default_rng(0)) == 1.0
    assert deflated_sharpe(np.zeros(100), [0.0]) == 0.0


@pytest.mark.parametrize("bad", [[0.01] * 10, [np.nan] * 100])
def test_bad_input_is_rejected(bad):
    with pytest.raises(ValueError):
        t_test(bad)


def test_bootstrap_agrees_with_t_test_on_independent_days():
    excess = noise() + 0.0005
    rng = np.random.default_rng(1)
    result = block_bootstrap(excess, rng, samples=50_000, block_days=1)
    assert result == pytest.approx(t_test(excess)[1], abs=0.006)


def test_bootstrap_does_not_depend_on_length_being_a_whole_number_of_blocks():
    excess = noise(days=1007)
    p_value = block_bootstrap(excess, np.random.default_rng(1), block_days=20)
    assert p_value == pytest.approx(0.5, abs=0.03)


def test_bonferroni():
    assert bonferroni(0.01, 3) == pytest.approx(0.03)
    assert bonferroni(0.5, 3) == 1
    with pytest.raises(ValueError):
        bonferroni(0.5, 0)


def test_deflated_sharpe_reproduces_the_paper():
    # Bailey and Lopez de Prado (2014), "A numerical example", page 10.
    sharpe, variance = 2.5 / 250**0.5, 0.5 / 250
    best = expected_best_sharpe(variance, 100)
    assert best == pytest.approx(0.1132, abs=1e-4)
    assert probabilistic_sharpe(sharpe, best, 1250, -3, 10) == pytest.approx(
        0.9004, abs=1e-4
    )
    for trials, skewness, kurtosis in ((46, -3, 10), (88, 0, 3)):
        best = expected_best_sharpe(variance, trials)
        result = probabilistic_sharpe(sharpe, best, 1250, skewness, kurtosis)
        assert result == pytest.approx(0.9505, abs=1e-4)


def test_expected_best_matches_simulation():
    best = np.random.default_rng(0).normal(size=(20_000, 100)).max(axis=1).mean()
    assert expected_best_sharpe(1.0, 100) == pytest.approx(best, abs=0.03)


def test_deflated_sharpe_falls_as_more_variants_are_tried():
    excess = noise() + 0.001
    spread = [0.0, 0.05, 0.1]
    results = [deflated_sharpe(excess, spread * n) for n in (1, 5, 50)]
    assert results == sorted(results, reverse=True)
    assert deflated_sharpe(excess, [0.1]) == pytest.approx(1 - t_test(excess)[1], 0.01)
