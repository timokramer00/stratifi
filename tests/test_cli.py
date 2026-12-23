import pytest

from stratifi import data
from stratifi.cli import main


@pytest.fixture(autouse=True)
def work_in_empty_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(data.TOKEN_VARIABLE, raising=False)


def test_metrics_demo_is_labelled_and_complete(capsys):
    assert main(["metrics", "SPY", "--demo"]) == 0
    output = capsys.readouterr().out
    for text in ("SYNTHETIC", "2000-01-03", "Volatility", "Sharpe", "drawdown"):
        assert text in output
    assert "default: cash earns nothing" in output


def test_errors_are_short_and_set_the_exit_code(capsys):
    assert main(["metrics", "SPY"]) == 1
    assert "TIINGO_API_KEY" in capsys.readouterr().err
