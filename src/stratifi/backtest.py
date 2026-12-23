"""Turn target weights into returns after costs, without look-ahead."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stratifi.metrics import sharpe_ratio
from stratifi.strategies import Strategy, fixed_mix
from stratifi.trials import TrialLog

# A signal from the close of day t is traded at the close of day t+1. The first
# return it can earn runs from t+1 to t+2, and is dated t+2.
SIGNAL_DELAY = 2


class LookAheadError(Exception):
    """A strategy's past signals changed when only future prices were changed."""


def portfolio_returns(
    targets: pd.DataFrame,
    prices: pd.DataFrame,
    cash_returns: pd.Series,
    cost_bps: float,
    first_day: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Calculate daily portfolio returns, before and after costs.

    Args:
        targets: Wanted weights, dated by the last price the signal used.
        prices: Adjusted closing prices on the same dates.
        cash_returns: Daily return on money that is not invested.
        cost_bps: Cost of each trade in basis points (1 = 0.01%) of the amount
            bought or sold. Moving from one ETF to another is two trades.
        first_day: Date of the first return to include. By default, the first
            day on which the strategy has a position.

    Returns:
        A table with, for each day: ``gross`` (return before costs), ``net``
        (after costs), ``turnover`` (amount traded to set up that day's
        position, as a fraction of the portfolio) and ``exposure`` (share
        invested in ETFs).
    """
    if not 0 <= cost_bps <= 1000:
        raise ValueError("Costs must be between 0 and 1000 basis points.")
    if not targets.index.equals(prices.index):
        raise ValueError("Targets and prices must have the same dates.")

    weights = targets.shift(SIGNAL_DELAY).iloc[1:]
    asset = prices[targets.columns].pct_change(fill_method=None).iloc[1:]
    cash = cash_returns.reindex(weights.index)
    if first_day is None:
        has_position = weights.notna().all(axis=1)
        if not has_position.any():
            raise ValueError("Not enough history: the strategy never has a position.")
        first_day = has_position.idxmax()
    weights, asset, cash = (x.loc[first_day:] for x in (weights, asset, cash))
    if weights.empty or weights.isna().any().any():
        raise ValueError("The strategy has missing targets after its first position.")
    if asset.isna().any().any() or cash.isna().any():
        raise ValueError("Prices or cash returns are missing.")
    if (weights < 0).any().any() or (weights.sum(axis=1) > 1 + 1e-9).any():
        raise ValueError("Weights must be 0 or more and add up to at most 1.")

    dates = weights.index
    w, r, c = weights.to_numpy(), asset.to_numpy(), cash.to_numpy()
    exposure = w.sum(axis=1)
    gross = (w * r).sum(axis=1) + (1 - exposure) * c

    # Prices move, so weights drift away from their targets during the day. Only
    # the difference between the drifted and the new weights has to be traded.
    drifted = w * (1 + r) / (1 + gross)[:, None]
    before = np.vstack([np.zeros(w.shape[1]), drifted[:-1]])  # Start in cash.
    turnover = np.abs(w - before).sum(axis=1)
    net = (1 - cost_bps / 10_000 * turnover) * (1 + gross) - 1
    return pd.DataFrame(
        {"gross": gross, "net": net, "turnover": turnover, "exposure": exposure},
        index=dates,
    )


def check_no_look_ahead(
    strategy: Strategy, prices: pd.DataFrame, checks: int = 8
) -> None:
    """Raise ``LookAheadError`` if future prices influence past signals.

    At several dates, all later prices are multiplied by 3, divided by 3 and
    scrambled. An honest strategy cannot know this, so its signals up to that
    date must stay exactly the same. This catches mistakes well, but cannot prove
    that a strategy is honest: a rule may still contain knowledge of the past
    that its author had when choosing it.
    """
    original = strategy.targets(prices)
    rng = np.random.default_rng(0)
    # Early dates matter too: filling the warm-up period backwards is look-ahead.
    spread = np.linspace(1, len(prices) - 1, checks, dtype=int)
    cuts = np.unique(np.concatenate([[5, 20, 60, len(prices) - 2], spread]))
    for cut in cuts[(cuts > 0) & (cuts < len(prices))]:
        later = len(prices) - cut
        noise = np.exp(rng.normal(0, 0.5, (later, prices.shape[1])))
        for change in (3.0, 1 / 3, noise):
            altered = prices.copy()
            altered.iloc[cut:] = altered.iloc[cut:].to_numpy() * change
            signals = strategy.targets(altered)
            if not signals.iloc[:cut].equals(original.iloc[:cut]):
                raise LookAheadError(
                    f"{strategy.name}: signals before {prices.index[cut]:%Y-%m-%d} "
                    "depend on later prices."
                )


@dataclass(frozen=True)
class Backtest:
    """One strategy and its two simple baselines over identical dates."""

    strategy: Strategy
    source: str
    cost_bps: float
    result: pd.DataFrame
    benchmark: pd.Series  # Buy-and-hold in the index fund, after costs.
    mix: pd.Series  # Index fund plus cash, with the strategy's average exposure.
    cash: pd.Series

    @property
    def excess(self) -> pd.Series:
        """Daily return above the index fund, both after costs."""
        return self.result["net"] - self.benchmark


def daily_sharpe(returns: pd.Series) -> float:
    """Sharpe ratio per day (not annualised), or 0 for returns without risk."""
    value = sharpe_ratio(returns) / 252**0.5
    return value if math.isfinite(value) else 0.0


def run_backtest(
    strategy: Strategy,
    prices: pd.DataFrame,
    cash_returns: pd.Series,
    *,
    benchmark: str,
    cost_bps: float,
    source: str,
    log: TrialLog,
    chosen_end: str | None = None,
) -> Backtest:
    """Check, run and log one strategy variant. Failures are logged too.

    ``source`` names where the prices came from, such as "tiingo" or "synthetic".
    ``chosen_end`` is an end date picked by the user. Picking dates is another way
    to try variants, so it is recorded; simply having newer data is not.
    """
    config = {
        "strategy": strategy.name,
        "params": strategy.params,
        "benchmark": benchmark,
        "cost_bps": cost_bps,
        "first_price": f"{prices.index[0]:%Y-%m-%d}",
        "chosen_end": chosen_end,
        "source": source,
    }
    try:
        check_no_look_ahead(strategy, prices)
        result = portfolio_returns(
            strategy.targets(prices), prices, cash_returns, cost_bps
        )
        # The mix uses the average exposure over the whole test. Nobody knew that
        # in advance; it is a yardstick for timing skill, not a strategy.
        baselines = [
            portfolio_returns(
                fixed_mix(benchmark, weight).targets(prices),
                prices,
                cash_returns,
                cost_bps,
                first_day=result.index[0],
            )["net"]
            for weight in (1.0, float(result["exposure"].mean()))
        ]
        test = Backtest(
            strategy,
            source,
            cost_bps,
            result,
            *baselines,
            cash_returns.reindex(result.index),
        )
        sharpe = daily_sharpe(test.excess)
    except Exception as error:
        log.add(
            config=config, status="failed", error=f"{type(error).__name__}: {error}"
        )
        raise
    log.add(
        config=config,
        status="completed",
        first_return=f"{result.index[0]:%Y-%m-%d}",
        last_return=f"{result.index[-1]:%Y-%m-%d}",
        days=len(result),
        excess_daily_sharpe=sharpe,
    )
    return test
