"""Choose settings on past data only, then judge them on later data."""

import math

import numpy as np
import pandas as pd

from stratifi.backtest import portfolio_returns
from stratifi.metrics import sharpe_ratio
from stratifi.strategies import Strategy


def _common_targets(strategies: list[Strategy], prices: pd.DataFrame):
    """Return every variant's targets with the same columns."""
    tables = [strategy.targets(prices) for strategy in strategies]
    columns = sorted({column for table in tables for column in table})
    result = []
    for table in tables:
        ready = table.notna().all(axis=1)
        wide = table.reindex(columns=columns)
        # An ETF that a variant doesn't use has weight 0, once that variant started.
        result.append(wide.fillna(0.0).where(ready))
    return result


def choose_on_past(
    variants: list[Strategy],
    cash_returns: pd.Series,
    *,
    cost_bps: float,
    train_days: int,
    test_days: int | None = None,
) -> Strategy:
    """Combine several variants into one strategy that picks among them honestly.

    After ``train_days`` returns, the variant with the best Sharpe ratio after
    costs is chosen and followed. Two versions:

    - ``test_days=None`` is a **single split**, the simple baseline: choose once
      and follow that variant for the rest of the history.
    - ``test_days=252`` is a **walk-forward** test: choose again every 252 days,
      using all data up to then. It adds many separate test periods, so the
      result depends less on one lucky split.

    The result is an ordinary strategy. Its targets are missing during the first
    training period, so the backtest only judges out-of-sample days. It passes
    through the same look-ahead check and costs as any other strategy, including
    the cost of changing from one variant to another.
    """
    if not variants:
        raise ValueError("Need at least one variant.")
    if train_days < 60 or (test_days is not None and test_days < 1):
        raise ValueError("Train on at least 60 days and test on at least 1 day.")

    def targets(prices: pd.DataFrame) -> pd.DataFrame:
        tables = _common_targets(variants, prices)
        # Compare the variants over identical dates.
        ready = np.logical_and.reduce([t.notna().all(axis=1) for t in tables])
        if not ready.any():
            raise ValueError("Not enough history for every variant.")
        first = int(np.argmax(ready)) + 2  # Row of the first return earned.
        first_choice = first + train_days - 1
        if first_choice >= len(prices) - 2:
            raise ValueError("Not enough history left to test on.")
        history = [
            portfolio_returns(
                table, prices, cash_returns, cost_bps, first_day=prices.index[first]
            )["net"]
            for table in tables
        ]
        combined = pd.DataFrame(np.nan, index=prices.index, columns=tables[0].columns)
        step = test_days or len(prices)
        for row in range(first_choice, len(prices), step):
            today = prices.index[row]
            scores = []
            for net in history:
                past = net.loc[:today]
                score = sharpe_ratio(past, cash_returns.loc[past.index])
                scores.append(score if math.isfinite(score) else -math.inf)
            best = tables[int(np.argmax(scores))]
            combined.iloc[row : row + step] = best.iloc[row : row + step]
        return combined

    return Strategy(
        "single split" if test_days is None else "walk-forward",
        {
            "variants": [{"strategy": v.name, **v.params} for v in variants],
            "train_days": train_days,
            "test_days": test_days,
        },
        targets,
    )
