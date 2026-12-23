import pandas as pd
import pytest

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
