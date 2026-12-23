import numpy as np
import pandas as pd
import pytest

from stratifi.backtest import (
    LookAheadError,
    check_no_look_ahead,
    portfolio_returns,
    run_backtest,
)
from stratifi.strategies import (
    Strategy,
    fixed_mix,
    momentum_rotation,
    moving_average,
)
from stratifi.synthetic import demo_prices
from stratifi.trials import TrialLog


def table(**columns):
    length = len(next(iter(columns.values())))
    index = pd.bdate_range("2024-01-01", periods=length)
    return pd.DataFrame(columns, index=index, dtype=float)


def constant_cash(prices, rate=0.0):
    return pd.Series(rate, index=prices.index[1:])


def test_signal_first_earns_the_return_two_days_later():
    prices = table(A=[100, 110, 121, 133.1, 133.1])
    # The signal turns on at the close of day 1. It is traded at the close of day
    # 2, so it misses day 2's gain and earns day 3's.
    targets = table(A=[0, 1, 1, 1, 1])
    result = portfolio_returns(targets, prices, constant_cash(prices), 0)
    assert result.index[0] == prices.index[2]
    assert result["net"].tolist() == pytest.approx([0, 0.10, 0])


def test_costs_match_hand_calculation():
    prices = table(A=[100, 100, 100, 110, 110], B=[50, 50, 50, 50, 55])
    targets = table(A=[1, 1, 0, 0, 0], B=[0, 0, 1, 1, 1])
    result = portfolio_returns(targets, prices, constant_cash(prices), 100)
    # Buy A (1 trade), hold A, then sell A and buy B (2 trades). Each costs 1%.
    assert result["turnover"].tolist() == pytest.approx([1, 0, 2])
    assert result["net"].tolist() == pytest.approx([0.99 - 1, 0.10, 0.98 * 1.10 - 1])


def test_drift_must_be_traded_back():
    prices = table(A=[100, 100, 200, 200])
    targets = table(A=[0.5] * 4)
    result = portfolio_returns(targets, prices, constant_cash(prices), 0)
    # Half doubles: 1.0 of 1.5 is now in A, so 2/3 must go back to 1/2.
    assert result["turnover"].tolist() == pytest.approx([0.5, 2 / 3 - 0.5])


def test_uninvested_money_earns_cash():
    prices = table(A=[100, 100, 100, 100])
    result = portfolio_returns(
        table(A=[0.25] * 4), prices, constant_cash(prices, 0.01), 0
    )
    assert result["net"].tolist() == pytest.approx([0.0075] * 2)


@pytest.mark.parametrize("weights", [[-0.1, 0.5], [0.6, 0.6]])
def test_shorting_and_borrowing_are_rejected(weights):
    prices = table(A=[100.0] * 4, B=[100.0] * 4)
    targets = table(A=[weights[0]] * 4, B=[weights[1]] * 4)
    with pytest.raises(ValueError, match="Weights"):
        portfolio_returns(targets, prices, constant_cash(prices), 0)


@pytest.mark.parametrize(
    "strategy",
    [moving_average("A", 20), momentum_rotation(["A", "B"], 60), fixed_mix("A", 0.6)],
)
def test_higher_costs_never_improve_results(strategy):
    prices = demo_prices(["A", "B"], days=1000)
    targets = strategy.targets(prices)
    cash = constant_cash(prices, 0.0001)
    nets = [
        portfolio_returns(targets, prices, cash, cost)["net"]
        for cost in (0, 1, 5, 20, 100, 1000)
    ]
    for cheaper, dearer in zip(nets, nets[1:], strict=False):
        assert (dearer <= cheaper).all()
        assert (1 + dearer).prod() < (1 + cheaper).prod()


def cheat(function):
    return Strategy("cheat", {}, function)


CHEATS = {
    "tomorrow's price": lambda p: (p.shift(-1) > p).astype(float),
    "whole-period average": lambda p: (p > p.mean()).astype(float),
    "whole-period high": lambda p: p / p.max(),
    "filled backwards": lambda p: (p.rolling(50).mean().bfill() < p).astype(float),
    "centred average": lambda p: (p > p.rolling(21, center=True).mean()).astype(float),
}


@pytest.mark.parametrize("name", CHEATS)
def test_cheating_strategies_are_caught(name):
    prices = demo_prices(["A"], days=1000)
    with pytest.raises(LookAheadError):
        check_no_look_ahead(cheat(CHEATS[name]), prices)


@pytest.mark.parametrize(
    "strategy",
    [moving_average("A"), momentum_rotation(["A", "B"]), fixed_mix("A", 1)],
)
def test_honest_strategies_pass(strategy):
    check_no_look_ahead(strategy, demo_prices(["A", "B"], days=1000))


def test_moving_average_matches_hand_calculation():
    prices = table(A=[1, 2, 3, 1])
    result = moving_average("A", 2).targets(prices)["A"].tolist()
    assert np.isnan(result[0])
    assert result[1:] == [1, 1, 0]


def test_rotation_picks_the_winner_or_cash():
    index = pd.bdate_range("2024-01-29", "2024-04-02")
    a = pd.Series(100.0, index=index)
    b = pd.Series(100.0, index=index)
    a.loc["2024-01-31":] = 120  # A leads when February starts.
    a.loc["2024-02-20":] = 90  # By March and April nothing has risen.
    targets = momentum_rotation(["A", "B"], 3).targets(pd.DataFrame({"A": a, "B": b}))
    assert targets.loc[:"2024-01-31"].isna().all().all()
    assert targets.loc["2024-02-01"].tolist() == [1, 0]
    assert targets.loc["2024-02-29"].tolist() == [1, 0]
    assert targets.loc["2024-03-01"].tolist() == [0, 0]


def run(strategy, prices, log, **changes):
    options = {"benchmark": "A", "cost_bps": 5, "source": "synthetic", "log": log}
    return run_backtest(strategy, prices, constant_cash(prices), **(options | changes))


def test_baselines_use_the_same_dates_and_exposure(tmp_path):
    prices = demo_prices(["A"], days=600)
    test = run(moving_average("A", 50), prices, TrialLog(tmp_path / "log"))
    assert test.benchmark.index.equals(test.result.index)
    assert test.mix.index.equals(test.result.index)
    # Correct first day: signal on row 49, plus the two-day delay.
    assert test.result.index[0] == prices.index[51]


def test_buy_and_hold_has_no_excess_return(tmp_path):
    prices = demo_prices(["A"], days=300)
    test = run(fixed_mix("A", 1.0), prices, TrialLog(tmp_path / "log"))
    assert test.excess.abs().max() < 1e-12


def test_every_run_is_logged_including_failures(tmp_path):
    prices = demo_prices(["A"], days=600)
    log = TrialLog(tmp_path / "folder" / "log.jsonl")
    run(moving_average("A", 50), prices, log)
    run(moving_average("A", 50), prices, log)
    run(moving_average("A", 100), prices, log)
    run(moving_average("A", 100), prices, log, source="other")
    with pytest.raises(LookAheadError):
        run(cheat(CHEATS["whole-period high"]), prices, log)
    with pytest.raises(ValueError):
        run(moving_average("A", 5000), prices, log)
    statuses = [r["status"] for r in log.records()]
    assert statuses == ["completed"] * 4 + ["failed"] * 2
    assert len(log.variants("synthetic")) == 2  # The repeat counts once.
    assert len(log.variants("other")) == 1


def test_damaged_log_is_not_silently_ignored(tmp_path):
    path = tmp_path / "log"
    path.write_text("{broken\n")
    with pytest.raises(ValueError, match="line 1"):
        TrialLog(path).records()
