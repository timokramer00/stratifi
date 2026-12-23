import math

import pandas as pd
import pytest

from stratifi import metrics
from stratifi.metrics import daily_returns


def make_prices(values):
    """Made-up prices on consecutive business days."""
    dates = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=dates, dtype=float)


def test_daily_returns_match_hand_calculation():
    # 100 -> 102 is +2%; 102 -> 96.9 is -5%; no change is 0%.
    result = daily_returns(make_prices([100, 102, 96.9, 96.9]))
    assert result.tolist() == pytest.approx([0.02, -0.05, 0.0])


def test_daily_returns_are_dated_on_the_day_they_are_earned():
    prices = make_prices([100, 102, 96.9])
    assert daily_returns(prices).index.tolist() == prices.index[1:].tolist()


def test_daily_returns_compound_to_the_total_return():
    prices = make_prices([50, 55, 44, 60])
    growth = (1 + daily_returns(prices)).prod()
    assert growth == pytest.approx(60 / 50)


def test_daily_returns_accept_exactly_two_prices():
    result = daily_returns(make_prices([100, 103]))
    assert result.tolist() == pytest.approx([0.03])


@pytest.mark.parametrize("values", [[], [100]])
def test_daily_returns_need_at_least_two_prices(values):
    with pytest.raises(ValueError):
        daily_returns(make_prices(values))


@pytest.mark.parametrize(
    "values", [[None, 100, 101], [100, None, 101], [100, 101, None]]
)
def test_daily_returns_reject_missing_prices(values):
    with pytest.raises(ValueError):
        daily_returns(make_prices(values))


def make_returns(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-02", periods=len(values)))


def test_volatility_matches_hand_calculation():
    # Mean 0.02; squared distances 0.0001 + 0 + 0.0001; divided by 3 - 1.
    result = metrics.annualised_volatility(make_returns([0.01, 0.02, 0.03]))
    assert result == pytest.approx(0.01 * 252**0.5)


def test_sharpe_matches_hand_calculation():
    result = metrics.sharpe_ratio(make_returns([0.01, 0.02, 0.03]))
    assert result == pytest.approx(2 * 252**0.5)


def test_sharpe_subtracts_the_risk_free_rate():
    returns = make_returns([0.01, 0.02, 0.03])
    annual = 1.01**252 - 1  # Exactly 1% a day.
    assert metrics.sharpe_ratio(returns, annual) == pytest.approx(252**0.5)
    cash = make_returns([0.01, 0.01, 0.01])
    assert metrics.sharpe_ratio(returns, cash) == pytest.approx(252**0.5)


def test_sharpe_rejects_cash_on_other_dates():
    returns = make_returns([0.01, 0.02, 0.03])
    with pytest.raises(ValueError, match="same dates"):
        metrics.sharpe_ratio(returns, returns.iloc[1:])


def test_constant_prices_have_no_risk_and_no_sharpe():
    returns = daily_returns(make_prices([100, 100, 100, 100]))
    assert metrics.annualised_volatility(returns) == 0
    assert math.isnan(metrics.sharpe_ratio(returns))
    assert metrics.max_drawdown(returns) == 0


def test_steady_growth_has_no_sharpe_despite_rounding():
    returns = daily_returns(make_prices([100 * 1.01**i for i in range(50)]))
    assert math.isnan(metrics.sharpe_ratio(returns))


def test_drawdown_matches_hand_calculation():
    # Value: 1.10, 0.88, 1.32. The fall from 1.10 to 0.88 is 20%.
    returns = make_returns([0.10, -0.20, 0.50])
    assert metrics.drawdowns(returns).tolist() == pytest.approx([0, -0.2, 0])
    assert metrics.max_drawdown(returns) == pytest.approx(-0.2)


def test_loss_on_day_one_is_a_drawdown():
    assert metrics.max_drawdown(make_returns([-0.1, 0.05])) == pytest.approx(-0.1)


def test_annual_growth_compounds():
    returns = make_returns([0.001] * 504)
    assert metrics.annual_growth(returns) == pytest.approx(1.001**252 - 1)


@pytest.mark.parametrize(
    "function", [metrics.annualised_volatility, metrics.sharpe_ratio]
)
def test_risk_metrics_reject_bad_input(function):
    with pytest.raises(ValueError):
        function(make_returns([0.01]))
    with pytest.raises(ValueError):
        function(make_returns([0.01, None, 0.02]))
