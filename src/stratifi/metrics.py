"""Basic performance metrics for daily prices."""

import pandas as pd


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
