"""Could these results be luck? Simple tests first, then stricter ones.

Every function works on daily *excess* returns: strategy minus index fund. A
p-value is the chance of seeing an average at least this good if the strategy had
no real advantage. Small means luck is an unlikely explanation. It is not the
chance that the strategy is lucky.
"""

import math
from statistics import NormalDist

import numpy as np

MINIMUM_DAYS = 60
BLOCK_DAYS = 21  # About one trading month.
_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649015329


def _as_array(excess) -> np.ndarray:
    values = np.asarray(excess, dtype=float)
    if values.ndim != 1 or len(values) < MINIMUM_DAYS:
        raise ValueError(f"Need at least {MINIMUM_DAYS} daily returns.")
    if not np.isfinite(values).all():
        raise ValueError("Some returns are missing.")
    return values


def t_test(excess) -> tuple[float, float]:
    """Test whether the average excess return is above zero.

    Returns the t-statistic, which is the average divided by its standard error,
    and a one-sided p-value. The p-value uses the normal distribution, which is
    almost the same as the t distribution for the hundreds of days we need.

    It assumes the days are independent. Handy rule: t is roughly the annual
    Sharpe ratio of the excess returns times the square root of the years.
    """
    values = _as_array(excess)
    error = values.std(ddof=1) / math.sqrt(len(values))
    if error < 1e-14:  # No variation: identical to the benchmark.
        return 0.0, 1.0
    t = float(values.mean() / error)
    return t, 1 - _NORMAL.cdf(t) if t < 5 else _NORMAL.cdf(-t)


def block_bootstrap(
    excess,
    rng: np.random.Generator,
    *,
    samples: int = 10_000,
    block_days: int = BLOCK_DAYS,
) -> float:
    """Return a one-sided p-value without assuming independent days.

    What it adds to the t-test: if good days tend to follow good days, the t-test
    is too optimistic. Here we first subtract the average, creating a world
    without an advantage. We then build many new histories by gluing together
    randomly chosen runs of consecutive days, which keeps short-term patterns.
    The p-value is the share of those histories that do at least as well as the
    real one.

    This is the circular block bootstrap (Politis and Romano, 1992): a run that
    reaches the end continues at the beginning.
    """
    values = _as_array(excess)
    days = len(values)
    if not 1 <= block_days <= days // 2:
        raise ValueError("Blocks must be between 1 day and half the history.")
    if values.std() < 1e-14:
        return 1.0
    centred = values - values.mean()
    # Running totals give the sum of any block with a single subtraction.
    totals = np.concatenate([[0.0], np.cumsum(np.tile(centred, 2))])
    blocks, rest = divmod(days, block_days)
    full = totals[block_days : block_days + days] - totals[:days]
    short = totals[rest : rest + days] - totals[:days]

    as_good = 0
    batch = max(1, 2_000_000 // blocks)  # Limits memory use.
    for start in range(0, samples, batch):
        size = min(batch, samples - start)
        sums = full[rng.integers(0, days, (size, blocks))].sum(axis=1)
        sums += short[rng.integers(0, days, size)]
        as_good += int((sums >= values.sum()).sum())
    return (as_good + 1) / (samples + 1)


def bonferroni(p_value: float, trials: int) -> float:
    """Correct a p-value for having tried several variants.

    With 100 useless variants, about 5 pass a 5% test by luck. Multiplying the
    p-value by the number of variants keeps the chance of *any* false alarm at 5%
    or less. It is too strict when the variants resemble each other.
    """
    if trials < 1:
        raise ValueError("There must be at least one trial.")
    return min(1.0, p_value * trials)


def expected_best_sharpe(variance: float, trials: int) -> float:
    """Return the best Sharpe ratio to expect from luck alone (paper's Eq. 1)."""
    if trials < 1 or variance < 0:
        raise ValueError("Need at least one trial and a variance of 0 or more.")
    if trials == 1:
        return 0.0
    return math.sqrt(variance) * (
        (1 - _EULER_GAMMA) * _NORMAL.inv_cdf(1 - 1 / trials)
        + _EULER_GAMMA * _NORMAL.inv_cdf(1 - 1 / (trials * math.e))
    )


def probabilistic_sharpe(
    sharpe: float, threshold: float, days: int, skewness: float, kurtosis: float
) -> float:
    """Return the confidence that the true Sharpe ratio exceeds a threshold.

    Both ratios are daily, not annualised. Kurtosis is 3 for a normal
    distribution (not the "excess" kurtosis, which is 0).
    """
    spread = 1 - skewness * sharpe + (kurtosis - 1) / 4 * sharpe**2
    if spread <= 0:
        raise ValueError("Skewness and kurtosis do not allow this calculation.")
    return _NORMAL.cdf((sharpe - threshold) * math.sqrt(days - 1) / math.sqrt(spread))


def deflated_sharpe(excess, trial_sharpes) -> float:
    """Return the deflated Sharpe ratio, a confidence between 0 and 1.

    What it adds to Bonferroni: it asks whether the Sharpe ratio beats the *best*
    one expected from luck, given how many variants were tried and how much their
    results differ. It also allows for lopsided returns and extreme days. The
    paper requires more than 0.95.

    This is stricter than a 5% test. It compares the result with the average
    lucky winner, and then demands a clear margin on top.

    Args:
        excess: Daily excess returns of the chosen variant.
        trial_sharpes: Daily Sharpe ratio of every variant tried, including the
            chosen one.

    Source: Bailey and Lopez de Prado (2014), "The Deflated Sharpe Ratio:
    Correcting for Selection Bias, Backtest Overfitting and Non-Normality",
    Equation 2. https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
    The tests reproduce the paper's worked example.
    """
    values = _as_array(excess)
    sharpes = np.asarray(trial_sharpes, dtype=float)
    if len(sharpes) < 1 or not np.isfinite(sharpes).all():
        raise ValueError("Need the Sharpe ratio of every trial.")
    deviation = values.std(ddof=1)
    if deviation < 1e-14:
        return 0.0
    standard = (values - values.mean()) / values.std()
    variance = float(sharpes.var(ddof=1)) if len(sharpes) > 1 else 0.0
    return probabilistic_sharpe(
        sharpe=float(values.mean() / deviation),
        threshold=expected_best_sharpe(variance, len(sharpes)),
        days=len(values),
        skewness=float((standard**3).mean()),
        kurtosis=float((standard**4).mean()),
    )
