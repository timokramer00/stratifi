"""Basic performance metrics for daily prices."""

import pandas as pd

TRADING_DAYS = 252  # Approximate number of US trading days in a year.
_ALMOST_ZERO = 1e-12  # Below this, a standard deviation is only rounding noise.


def daily_returns(prices: pd.Series) -> pd.Series:
    """Return the simple daily returns of a price series.

    The return on day t is the fractional change in price since the previous
    trading day: 0.02 means +2%.

    Args:
        prices: Adjusted closing prices, indexed by date, oldest first.

    Returns:
        One return per day, indexed by the day it was earned. The first day has
        no previous price, so it is left out: n prices give n - 1 returns.

    Raises:
        ValueError: If there are fewer than two prices, or any price is missing.
    """

    if len(prices) < 2 or prices.isna().any():
        raise ValueError("There are fewer than two prices, or any price is missing.")

    values = prices / prices.shift(1) - 1

    return values.iloc[1:]


def _check_returns(returns: pd.Series, minimum: int) -> None:
    if len(returns) < minimum:
        raise ValueError(f"Need at least {minimum} returns, got {len(returns)}.")
    if returns.isna().any():
        raise ValueError("Some returns are missing.")


def annualised_volatility(returns: pd.Series) -> float:
    """Return how much daily returns swing around their average, per year.

    This is the sample standard deviation (dividing by n - 1) times the square
    root of 252. The square root appears because the variance of independent
    returns grows in proportion to time, and volatility is its square root.
    """
    _check_returns(returns, minimum=2)
    return float(returns.std(ddof=1) * TRADING_DAYS**0.5)


def daily_rate(annual_rate: float) -> float:
    """Convert a yearly interest rate to the daily rate that compounds to it."""
    return (1 + annual_rate) ** (1 / TRADING_DAYS) - 1


def sharpe_ratio(returns: pd.Series, risk_free: float | pd.Series = 0.0) -> float:
    """Return the annualised Sharpe ratio: extra return per unit of risk.

    Args:
        returns: Daily returns.
        risk_free: What cash would have earned. Either one yearly rate (0.03 is
            3% a year) or a series of daily cash returns on the same dates.

    Returns:
        Mean daily return above cash, divided by its standard deviation, times
        the square root of 252. NaN if the returns never vary, because the ratio
        would then divide by zero.
    """
    _check_returns(returns, minimum=2)
    if isinstance(risk_free, pd.Series):
        if not risk_free.index.equals(returns.index):
            raise ValueError("Cash returns and returns must have the same dates.")
        excess = returns - risk_free
        _check_returns(excess, minimum=2)
    else:
        excess = returns - daily_rate(risk_free)
    deviation = excess.std(ddof=1)
    if deviation < _ALMOST_ZERO:
        return float("nan")
    return float(excess.mean() / deviation * TRADING_DAYS**0.5)


def drawdowns(returns: pd.Series) -> pd.Series:
    """Return the fall from the highest value so far, for each day.

    0 means a new high and -0.2 means 20% below the peak. The starting value
    counts as a peak, so a loss on the first day is a drawdown.
    """
    _check_returns(returns, minimum=1)
    value = (1 + returns).cumprod()  # Growth of 1 unit of money.
    peak = value.cummax().clip(lower=1.0)
    return value / peak - 1


def max_drawdown(returns: pd.Series) -> float:
    """Return the worst drawdown, as a number at or below zero."""
    return float(drawdowns(returns).min())


def annual_growth(returns: pd.Series) -> float:
    """Return the constant yearly return that gives the same final value."""
    _check_returns(returns, minimum=1)
    growth = float((1 + returns).prod())
    return growth ** (TRADING_DAYS / len(returns)) - 1
