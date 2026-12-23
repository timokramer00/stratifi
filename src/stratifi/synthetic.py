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
