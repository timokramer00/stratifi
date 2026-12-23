"""Trading rules. Each turns prices into target weights.

A target weight of 1.0 in the row of day t means: having seen every price up to
and including the close of day t, we want all our money in that ETF. Whatever is
not invested stays in cash. The backtest, not the strategy, adds the trading
delay. Rows where a rule does not have enough history yet are NaN.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Strategy:
    """A rule together with the name and settings recorded in the trial log."""

    name: str
    params: dict
    targets: Callable[[pd.DataFrame], pd.DataFrame] = field(repr=False)


def moving_average(symbol: str, window: int = 200) -> Strategy:
    """Hold the ETF while its price is above its average of the last days."""
    if window < 2:
        raise ValueError("The window must be at least 2 days.")

    def targets(prices: pd.DataFrame) -> pd.DataFrame:
        price = prices[[symbol]]
        average = price.rolling(window).mean()
        return (price > average).astype(float).where(average.notna())

    return Strategy("moving average", {"symbol": symbol, "window": window}, targets)


def momentum_rotation(symbols: list[str], lookback: int = 252) -> Strategy:
    """Once a month, hold the ETF that rose most over the lookback period.

    If none of them rose, stay in cash. The choice is made on the first trading
    day of each month. "The last day of the month" would need to know that no
    more trading days follow, which is a small form of look-ahead.
    """
    if lookback < 1:
        raise ValueError("The lookback must be at least 1 day.")
    symbols = list(symbols)

    def targets(prices: pd.DataFrame) -> pd.DataFrame:
        table = prices[symbols]
        change = table / table.shift(lookback) - 1
        months = table.index.to_period("M")
        first_of_month = np.r_[False, months[1:] != months[:-1]]
        decisions = change[first_of_month].dropna()
        best = decisions.rank(axis=1, method="first", ascending=False) == 1
        weights = (best & (decisions > 0)).astype(float)
        return weights.reindex(table.index).ffill()

    return Strategy(
        "momentum rotation", {"symbols": symbols, "lookback": lookback}, targets
    )


def fixed_mix(symbol: str, weight: float) -> Strategy:
    """Always hold the same share in one ETF. A weight of 1 is buy-and-hold."""

    def targets(prices: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(float(weight), index=prices.index, columns=[symbol])

    return Strategy("fixed mix", {"symbol": symbol, "weight": weight}, targets)
