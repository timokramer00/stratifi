import pandas as pd
import pytest

from stratifi.backtest import check_no_look_ahead, portfolio_returns
from stratifi.strategies import fixed_mix, momentum_rotation, moving_average
from stratifi.synthetic import demo_prices
from stratifi.walk_forward import choose_on_past


def rise_then_fall():
    """A rises for 250 days and then falls; B does the opposite."""
    index = pd.bdate_range("2020-01-01", periods=600)
    a, b = [100.0], [100.0]
    for day in range(1, 600):
        wobble = 0.002 if day % 2 else -0.002
        trend = 0.001 if day < 250 else -0.001
        a.append(a[-1] * (1 + trend + wobble))
        b.append(b[-1] * (1 - trend + wobble))
    return pd.DataFrame({"A": a, "B": b}, index=index)


def choose(prices, test_days, train_days=200):
    cash = pd.Series(0.0, index=prices.index)
    return choose_on_past(
        [fixed_mix("A", 1), fixed_mix("B", 1)],
        cash,
        cost_bps=5,
        train_days=train_days,
        test_days=test_days,
    )


def test_single_split_chooses_once():
    prices = rise_then_fall()
    targets = choose(prices, None).targets(prices).dropna()
    assert (targets["A"] == 1).all()


def test_walk_forward_adapts_but_only_afterwards():
    prices = rise_then_fall()
    targets = choose(prices, 50).targets(prices).dropna()
    assert (targets["A"].loc[: prices.index[300]] == 1).all()
    assert targets["B"].iloc[-1] == 1


def test_first_choice_comes_after_exactly_the_training_returns():
    prices = rise_then_fall()
    targets = choose(prices, 50).targets(prices)
    # First return earned is on row 2, so 200 returns end on row 201.
    assert targets.first_valid_index() == prices.index[201]


@pytest.mark.parametrize("test_days", [None, 100])
def test_choice_has_no_look_ahead(test_days):
    prices = demo_prices(["A", "B"], days=900)
    cash = pd.Series(0.0, index=prices.index)
    variants = [moving_average("A", 30), momentum_rotation(["A", "B"], 60)]
    strategy = choose_on_past(
        variants, cash, cost_bps=5, train_days=250, test_days=test_days
    )
    check_no_look_ahead(strategy, prices)
    portfolio_returns(strategy.targets(prices), prices, cash, 5)


def test_too_little_history_is_explained():
    prices = rise_then_fall()
    with pytest.raises(ValueError, match="history"):
        choose(prices, 50, train_days=599).targets(prices)
