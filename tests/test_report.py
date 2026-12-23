import pandas as pd
import pytest

from stratifi import data, report
from stratifi.backtest import run_backtest
from stratifi.cli import main
from stratifi.strategies import Strategy, fixed_mix
from stratifi.synthetic import demo_prices
from stratifi.trials import TrialLog


@pytest.fixture(autouse=True)
def work_in_empty_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(data.TOKEN_VARIABLE, raising=False)


def run(strategy, prices, cash_rate=0.0):
    return run_backtest(
        strategy,
        prices,
        pd.Series(cash_rate, index=prices.index),
        benchmark="A",
        cost_bps=5,
        source="synthetic",
        log=TrialLog(),
    )


def skilled_test(edge):
    """An asset that beats the benchmark by ``edge`` a day, with some noise."""
    prices = demo_prices(["A", "Noise"], days=1500)
    noise = prices["Noise"].pct_change().fillna(0) * 0.2
    extra = noise - noise.mean() + edge
    prices["B"] = 100 * (1 + prices["A"].pct_change().fillna(0) + extra).cumprod()
    return run(fixed_mix("B", 1.0), prices)


def test_clear_advantage_is_evidence():
    verdict = report.judge(skilled_test(edge=0.0005), [0.1])
    assert verdict.text == report.EVIDENCE


def test_same_result_is_no_longer_evidence_after_many_trials():
    test = skilled_test(edge=0.00013)
    assert report.judge(test, [0.05]).text == report.EVIDENCE
    after_many = report.judge(test, [0.05] * 100)
    assert after_many.text == report.NOT_PROVEN
    assert after_many.trials == 100


def test_growing_slower_is_worse():
    prices = demo_prices(["A"], days=1500)
    prices["A"] = [100 * 1.0005**i * (1.001 if i % 2 else 1) for i in range(1501)]
    verdict = report.judge(run(fixed_mix("A", 0.5), prices), [0.0])
    assert verdict.text == report.DID_NOT_BEAT


def test_buy_and_hold_is_never_evidence():
    test = run(fixed_mix("A", 1.0), demo_prices(["A"], days=500))
    assert report.judge(test, [0.0]).text == report.DID_NOT_BEAT


def test_small_lucky_edge_is_not_proven():
    prices = demo_prices(["A", "B"], days=1500)
    change = prices["B"].pct_change().fillna(0)
    drift = prices["A"].pct_change().mean() - change.mean() + 0.0001
    prices["B"] = 100 * (1 + change + drift).cumprod()
    test = run(Strategy("b", {}, fixed_mix("B", 1).targets), prices)
    assert report.judge(test, [0.0]).text == report.NOT_PROVEN


@pytest.mark.parametrize("rule", ["moving-average", "rotation"])
def test_backtest_command_gives_a_labelled_report(rule, capsys):
    assert main(["backtest", rule, "--demo"]) == 0
    output = capsys.readouterr().out
    for text in ("SYNTHETIC", "VERDICT", "SPY", "same-share mix", "Variants tried"):
        assert text in output


def test_walk_forward_counts_every_variant(capsys):
    assert main(["walk-forward", "moving-average", "--demo"]) == 0
    output = capsys.readouterr().out
    assert "Single split" in output
    assert "Walk-forward" in output
    # Five settings, the single split and the walk-forward.
    assert len(TrialLog().variants("synthetic")) == 7
    main(["trials"])
    assert "7 different variants" in capsys.readouterr().out


def test_real_data_path_with_made_up_downloads(monkeypatch, capsys):
    """Exercise the non-demo route, cash ETF included, without the network."""
    prices = demo_prices(["SPY", "BIL"], days=1200)
    monkeypatch.setattr(
        "stratifi.cli.load_prices",
        lambda s, refresh: data.PriceHistory(s, prices[s], "2024-01-01", ("odd day",)),
    )
    assert main(["backtest", "moving-average"]) == 0
    output = capsys.readouterr().out
    assert "source: tiingo" in output
    assert "SPY: odd day." in output
    assert "SYNTHETIC" not in output


def test_lab_command(capsys):
    assert main(["lab", "bootstrap", "--simulations", "5"]) == 0
    assert "block bootstrap" in capsys.readouterr().out
