"""Experiments on made-up markets where we know the right answer.

They measure how often the tool is fooled by luck and how often it finds a real
signal. Every result is a proportion of simulations, so it has a simulation error:
``error`` is one standard error. These runs test the tool, not a strategy, and are
therefore not written to the trial log.
"""

import math

import numpy as np
import pandas as pd

from stratifi.backtest import daily_sharpe, portfolio_returns
from stratifi.significance import (
    block_bootstrap,
    bonferroni,
    deflated_sharpe,
    t_test,
)
from stratifi.strategies import Strategy, fixed_mix
from stratifi.synthetic import (
    autocorrelated_returns,
    planted_market,
    prices_from_returns,
    random_in_out,
    random_returns,
)
from stratifi.walk_forward import choose_on_past

LEVEL = 0.05
GATE_SIMULATIONS = 2000
DAYS_PER_YEAR = 252
# The definition of a "strong" signal in PLAN.md, fixed before running anything.
STRONG_SHARPE = 1.0
STRONG_YEARS = 10


def _proportion(hits: int, simulations: int) -> dict:
    # Adding one hit and one miss avoids claiming an error of 0 when nothing (or
    # everything) was hit; otherwise it hardly matters.
    adjusted = (hits + 1) / (simulations + 2)
    error = math.sqrt(adjusted * (1 - adjusted) / simulations)
    return {"rate": hits / simulations, "error": error}


def _excess(returns: np.ndarray, signal: np.ndarray) -> pd.Series:
    """Backtest an in/out signal, before costs, against buy-and-hold."""
    prices = prices_from_returns(returns).to_frame("A")
    cash = pd.Series(0.0, index=prices.index)
    targets = pd.DataFrame({"A": signal.astype(float)}, index=prices.index)
    strategy = portfolio_returns(targets, prices, cash, cost_bps=0)
    hold = fixed_mix("A", 1.0).targets(prices)
    benchmark = portfolio_returns(hold, prices, cash, 0, first_day=strategy.index[0])
    return strategy["net"] - benchmark["net"]


def gate(simulations: int = GATE_SIMULATIONS, seed: int = 1) -> pd.DataFrame:
    """Measure false alarms without skill, and detection with a planted signal.

    Cash earns nothing here. "Index earns 0%" is the hardest honest case: being
    out of the market costs nothing on average, so a random strategy truly equals
    the index and 5% should pass. When the index does earn a premium, random
    in/out strategies fall behind it and fewer than 5% should pass.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for premium in (0.0, 0.05):
        for sharpe in (0.0, 0.25, 0.5, STRONG_SHARPE):
            for years in (5, STRONG_YEARS, 20):
                hits = 0
                for _ in range(simulations):
                    returns, signal = planted_market(
                        years * DAYS_PER_YEAR, rng, sharpe, annual_return=premium
                    )
                    hits += t_test(_excess(returns, signal))[1] < LEVEL
                rows.append(
                    {
                        "index_earns": premium,
                        "planted_sharpe": sharpe,
                        "years": years,
                        **_proportion(hits, simulations),
                    }
                )
    return pd.DataFrame(rows)


def gate_checks(result: pd.DataFrame, simulations: int) -> dict[str, bool]:
    """Apply the pass conditions from PLAN.md to the results of ``gate``."""
    fair = result[(result.index_earns == 0) & (result.planted_sharpe == 0)]
    premium = result[(result.index_earns > 0) & (result.planted_sharpe == 0)]
    strong = result[
        (result.index_earns == 0)
        & (result.planted_sharpe == STRONG_SHARPE)
        & (result.years == STRONG_YEARS)
    ]
    # Three standard errors: the usual width for "within simulation error".
    margin = 3 * math.sqrt(LEVEL * (1 - LEVEL) / simulations)
    return {
        f"no skill: 5% pass, within {margin:.1%}": bool(
            ((fair.rate - LEVEL).abs() <= margin).all()
        ),
        "no skill, index earns a premium: at most 5% pass": bool(
            (premium.rate <= LEVEL + margin).all()
        ),
        "strong signal: found at least 80% of the time": bool(
            (strong.rate >= 0.8).all()
        ),
    }


def bootstrap_comparison(simulations: int = 2000, seed: int = 2) -> pd.DataFrame:
    """Compare false alarms of the t-test and the block bootstrap.

    Ten years of excess returns with a true average of zero. With autocorrelation
    0.2, one fifth of each day's surprise carries over to the next day. That is
    more than usual for ETFs and is meant to make the difference visible.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for correlation in (0.0, 0.2):
        hits = {"t-test": 0, "block bootstrap": 0}
        for _ in range(simulations):
            excess = autocorrelated_returns(2520, rng, correlation)
            hits["t-test"] += t_test(excess)[1] < LEVEL
            p_value = block_bootstrap(excess, rng, samples=2000)
            hits["block bootstrap"] += p_value < LEVEL
        for method, count in hits.items():
            rows.append(
                {
                    "autocorrelation": correlation,
                    "method": method,
                    **_proportion(count, simulations),
                }
            )
    return pd.DataFrame(rows)


def _many_trials(
    kind: str, trials: int, days: int, rng: np.random.Generator
) -> np.ndarray:
    """Return a table of excess returns: one row per strategy variant."""
    if kind == "same market":
        # Random in/out strategies in one market. Excess is minus the return
        # missed while out, so the variants resemble each other.
        returns = random_returns(days, rng, annual_return=0.0)
        out = np.array([~random_in_out(days, rng) for _ in range(trials)])
        return -(out * returns)
    excess = rng.normal(0, 0.01, (trials, days))
    if kind == "one has skill":
        excess[0] += 0.01 * STRONG_SHARPE / DAYS_PER_YEAR**0.5
    return excess


def selection_comparison(
    simulations: int = 1000, seed: int = 3, trials: int = 100
) -> pd.DataFrame:
    """Try 100 variants, keep the best, and see which corrections are fooled.

    For "one has skill", variant 0 has a true Sharpe ratio of 1 and the rate counts
    the times it was both the best and accepted. Otherwise nobody has skill and
    every acceptance is a false alarm.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for kind in ("unrelated", "same market", "one has skill"):
        hits = dict.fromkeys(
            ("uncorrected", "Bonferroni", "Bonferroni + bootstrap", "deflated Sharpe"),
            0,
        )
        for _ in range(simulations):
            excess = _many_trials(kind, trials, 2520, rng)
            sharpes = excess.mean(axis=1) / excess.std(axis=1, ddof=1)
            best = int(np.argmax(sharpes))
            if kind == "one has skill" and best != 0:
                continue
            winner = excess[best]
            p_value = t_test(winner)[1]
            resampled = block_bootstrap(winner, rng, samples=200 * trials)
            hits["uncorrected"] += p_value < LEVEL
            hits["Bonferroni"] += bonferroni(p_value, trials) < LEVEL
            hits["Bonferroni + bootstrap"] += bonferroni(resampled, trials) < LEVEL
            hits["deflated Sharpe"] += deflated_sharpe(winner, sharpes) > 1 - LEVEL
        for method, count in hits.items():
            rows.append(
                {
                    "variants": kind,
                    "method": method,
                    **_proportion(count, simulations),
                }
            )
    return pd.DataFrame(rows)


def _random_strategy(name: int, days: int, rng: np.random.Generator) -> Strategy:
    signal = random_in_out(days, rng).astype(float)
    return Strategy(
        "random", {"id": name}, lambda p: pd.DataFrame({"A": signal}, index=p.index)
    )


def overfitting(
    simulations: int = 200, seed: int = 4, variants: int = 50
) -> pd.DataFrame:
    """Pick the best of 50 random strategies and follow it on later data.

    The index earns nothing on average, so the true Sharpe ratio of every variant
    is 0. Shows the average annual Sharpe ratio during training and afterwards.
    """
    rng = np.random.default_rng(seed)
    days, train_days = 2520, 1260
    found = {"in sample": [], "single split": [], "walk-forward": []}
    for _ in range(simulations):
        returns = random_returns(days, rng, annual_return=0.0)
        prices = prices_from_returns(returns).to_frame("A")
        cash = pd.Series(0.0, index=prices.index)
        strategies = [_random_strategy(i, days + 1, rng) for i in range(variants)]
        in_sample = [
            daily_sharpe(
                portfolio_returns(s.targets(prices), prices, cash, 0)["net"].iloc[
                    :train_days
                ]
            )
            for s in strategies
        ]
        found["in sample"].append(max(in_sample))
        for name, test_days in (("single split", None), ("walk-forward", 252)):
            chosen = choose_on_past(
                strategies,
                cash,
                cost_bps=0,
                train_days=train_days,
                test_days=test_days,
            )
            net = portfolio_returns(chosen.targets(prices), prices, cash, 0)["net"]
            found[name].append(daily_sharpe(net))
    rows = []
    for name, values in found.items():
        yearly = np.array(values) * DAYS_PER_YEAR**0.5
        error = yearly.std(ddof=1) / simulations**0.5
        rows.append({"period": name, "sharpe": yearly.mean(), "error": error})
    return pd.DataFrame(rows)
