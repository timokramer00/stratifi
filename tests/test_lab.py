"""Smaller versions of the experiments in docs/synthetic-results.md."""

import numpy as np
import pytest

from stratifi import lab
from stratifi.synthetic import planted_market


def test_planted_signal_has_the_requested_strength():
    returns, signal = planted_market(1_000_000, np.random.default_rng(0), 2.0)
    excess = lab._excess(returns[:], signal)
    # Standard error of an annual Sharpe ratio over 3968 years is about 0.016.
    assert excess.mean() / excess.std() * 252**0.5 == pytest.approx(2.0, abs=0.06)


def test_gate():
    simulations = 200
    result = lab.gate(simulations, seed=10)
    assert all(lab.gate_checks(result, simulations).values())


def test_gate_checks_can_fail():
    result = lab.gate(5, seed=10)
    result["rate"] = 0.5
    assert not any(lab.gate_checks(result, 2000).values())


def rates(result, column):
    return result.set_index([column, "method"])["rate"]


def test_bootstrap_handles_autocorrelation_better_than_the_t_test():
    rate = rates(lab.bootstrap_comparison(500, seed=10), "autocorrelation")
    assert rate[0.2, "block bootstrap"] < rate[0.2, "t-test"]
    assert rate[0.2, "block bootstrap"] == pytest.approx(0.05, abs=0.03)


def test_best_of_100_is_fooled_only_without_correction():
    rate = rates(lab.selection_comparison(150, seed=10), "variants")
    assert rate["unrelated", "uncorrected"] > 0.95
    for method in ("Bonferroni", "Bonferroni + bootstrap", "deflated Sharpe"):
        assert rate["unrelated", method] < 0.05 + 3 * 0.018
        assert rate["same market", method] < 0.05 + 3 * 0.018


def test_overfitted_strategy_fails_out_of_sample():
    result = lab.overfitting(30, seed=10).set_index("period")
    assert result.sharpe["in sample"] > 0.4
    for period in ("single split", "walk-forward"):
        assert abs(result.sharpe[period]) < 3 * result.error[period]
