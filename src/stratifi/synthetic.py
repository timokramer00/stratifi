"""Made-up market data with known properties, for testing the tool itself."""

import numpy as np
import pandas as pd

from stratifi.metrics import daily_rate


def random_returns(
    days: int,
    rng: np.random.Generator,
    *,
    annual_return: float = 0.07,
    annual_volatility: float = 0.16,
) -> np.ndarray:
    """Return independent daily returns drawn from a normal distribution.

    Nothing in the past helps to predict the next return, so no strategy using
    these prices can have real skill.
    """
    daily_volatility = annual_volatility / 252**0.5
    return rng.normal(daily_rate(annual_return), daily_volatility, days)


def prices_from_returns(returns: np.ndarray, first_day: str = "2000-01-03"):
    """Turn returns into a price series that starts at 100."""
    growth = np.concatenate([[1.0], np.cumprod(1 + returns)])
    dates = pd.bdate_range(first_day, periods=len(growth))
    return pd.Series(100 * growth, index=dates)


def demo_prices(symbols: list[str], *, days: int = 2520, seed: int = 0) -> pd.DataFrame:
    """Return made-up prices for a demonstration. They are not market data."""
    rng = np.random.default_rng(seed)
    columns = {s: prices_from_returns(random_returns(days, rng)) for s in symbols}
    return pd.DataFrame(columns)


def random_in_out(
    days: int, rng: np.random.Generator, switch_chance: float = 0.05
) -> np.ndarray:
    """Return a random in/out signal that switches about once in 20 days."""
    switches = rng.random(days) < switch_chance
    switches[0] = rng.random() < 0.5  # Start in or out with equal chance.
    return np.cumsum(switches) % 2 == 1


def planted_market(
    days: int,
    rng: np.random.Generator,
    sharpe: float,
    *,
    annual_return: float = 0.0,
    annual_volatility: float = 0.16,
) -> tuple[np.ndarray, np.ndarray]:
    """Return market returns and an in/out signal that partly predicts them.

    ``sharpe`` is the true annual Sharpe ratio of the excess return from being in
    the market only when the signal is on, compared with always being in, when
    the market itself earns nothing on average. Zero means no skill.

    The signal has one more value than the returns, like prices. The value known
    at the close of day t predicts the return of day t+2, the first one that the
    backtest allows it to earn.
    """
    signal = random_in_out(days + 1, rng)
    # Let the return be volatility * (r * s + noise), where s is +1 or -1 and r is
    # the correlation. The excess is minus the return while out: its mean is r/2
    # and its variance 1/2 - r^2/4 (in units of volatility). Solving
    # mean / deviation = k for r gives the line below.
    k = sharpe / 252**0.5
    correlation = (2 * k**2 / (1 + k**2)) ** 0.5
    known = np.where(signal, 1.0, -1.0)
    push = np.concatenate([[0.0], known[: days - 1]])
    noise = rng.normal(0, 1, days) * (1 - correlation**2) ** 0.5
    volatility = annual_volatility / 252**0.5
    returns = daily_rate(annual_return) + volatility * (correlation * push + noise)
    return returns, signal


def autocorrelated_returns(
    days: int, rng: np.random.Generator, correlation: float
) -> np.ndarray:
    """Return zero-average returns in which each day resembles the one before."""
    noise = rng.normal(0, 0.01, days)
    returns = np.empty(days)
    returns[0] = noise[0] / (1 - correlation**2) ** 0.5
    for day in range(1, days):
        returns[day] = correlation * returns[day - 1] + noise[day]
    return returns
