"""The downloader is tested with made-up answers; no test uses the network."""

import io
import json
import urllib.error
import urllib.request

import pandas as pd
import pytest

from stratifi import data
from stratifi.data import DataError

TOKEN = "made-up-token"


def answer(rows):
    return io.BytesIO(json.dumps(rows).encode())


ROWS = [
    {"date": "2024-01-02T00:00:00.000Z", "close": 200.0, "adjClose": 100.0},
    {"date": "2024-01-03T00:00:00.000Z", "close": 202.0, "adjClose": 101.0},
    {"date": "2024-01-04T00:00:00.000Z", "close": 204.0, "adjClose": 102.0},
]


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setenv(data.TOKEN_VARIABLE, TOKEN)


def test_download_uses_adjusted_prices_and_keeps_the_token_out_of_the_url():
    requests = []

    def open_url(request, timeout):
        requests.append(request)
        return answer(ROWS)

    prices = data.download("spy", TOKEN, open_url)
    assert prices.tolist() == [100, 101, 102]
    assert prices.index[0] == pd.Timestamp("2024-01-02")
    assert "/SPY/prices" in requests[0].full_url
    assert TOKEN not in requests[0].full_url
    assert requests[0].get_header("Authorization") == f"Token {TOKEN}"


def test_token_is_not_forwarded_on_redirect():
    sent = []
    data.download("SPY", TOKEN, lambda r, timeout: sent.append(r) or answer(ROWS))
    handler = urllib.request.HTTPRedirectHandler()
    redirected = handler.redirect_request(
        sent[0], None, 302, "Found", {}, "https://elsewhere.example/"
    )
    assert not redirected.has_header("Authorization")


@pytest.mark.parametrize("code", [401, 404, 429, 500])
def test_http_errors_are_clear_and_do_not_leak_the_token(code):
    def open_url(request, timeout):
        raise urllib.error.HTTPError(request.full_url, code, TOKEN, {}, None)

    with pytest.raises(DataError, match=str(code)) as caught:
        data.download("SPY", TOKEN, open_url)
    assert TOKEN not in str(caught.value)


@pytest.mark.parametrize("body", [b"not json", b'{"detail": "no"}', b'[{"x": 1}]'])
def test_unexpected_answers_are_rejected(body):
    with pytest.raises(DataError):
        data.download("SPY", TOKEN, lambda r, timeout: io.BytesIO(body))


@pytest.mark.parametrize("symbol", ["", "../x", "A/B", "SPY?x=1", "."])
def test_unsafe_symbols_are_rejected(symbol):
    with pytest.raises(DataError, match="valid symbol"):
        data.load_prices(symbol)


def test_missing_token_is_explained(monkeypatch, tmp_path):
    monkeypatch.delenv(data.TOKEN_VARIABLE, raising=False)
    with pytest.raises(DataError, match=data.TOKEN_VARIABLE):
        data.load_prices("SPY", data_dir=tmp_path)


def test_cache_is_reused_until_refresh(token, tmp_path):
    calls = []

    def open_url(request, timeout):
        calls.append(request)
        return answer(ROWS)

    options = {"data_dir": tmp_path, "open_url": open_url}
    first = data.load_prices("SPY", **options)
    second = data.load_prices("SPY", **options)
    assert len(calls) == 1
    pd.testing.assert_series_equal(first.prices, second.prices, check_freq=False)
    assert first.downloaded == second.downloaded
    assert TOKEN not in (tmp_path / "SPY.json").read_text()
    data.load_prices("SPY", refresh=True, **options)
    assert len(calls) == 2


def test_bad_download_is_not_cached(token, tmp_path):
    rows = [*ROWS, {"date": "2024-01-05", "adjClose": 0}]
    with pytest.raises(DataError, match="2024-01-05"):
        data.load_prices(
            "X", data_dir=tmp_path, open_url=lambda r, timeout: answer(rows)
        )
    assert list(tmp_path.iterdir()) == []


def series(values, dates):
    return pd.Series(values, index=pd.to_datetime(dates), dtype=float)


@pytest.mark.parametrize(
    ("values", "dates", "message"),
    [
        ([1], ["2024-01-02"], "two prices"),
        ([1, 2], ["2024-01-02", "2024-01-02"], "Duplicate"),
        ([1, 2], ["2024-01-03", "2024-01-02"], "order"),
        ([1, None], ["2024-01-02", "2024-01-03"], "Missing"),
        ([1, -2], ["2024-01-02", "2024-01-03"], "positive"),
        ([1, float("inf")], ["2024-01-02", "2024-01-03"], "positive"),
    ],
)
def test_unusable_prices_are_rejected(values, dates, message):
    with pytest.raises(DataError, match=message):
        data.check_prices(series(values, dates))


def test_missing_trading_day_gives_a_warning():
    (warning,) = data.check_prices(series([1, 2], ["2024-01-02", "2024-01-04"]))
    assert "2024-01-03" in warning


@pytest.mark.parametrize(
    "holiday",
    ["2024-03-29", "2024-06-19", "2024-07-04", "2022-12-26", "2001-09-11"],
)
def test_exchange_holidays_are_not_missing(holiday):
    day = pd.Timestamp(holiday)
    index = pd.DatetimeIndex([day - pd.offsets.BDay(1), day + pd.offsets.BDay(1)])
    assert holiday not in data.missing_days(index).strftime("%Y-%m-%d")


def test_saturday_new_year_does_not_close_the_exchange_on_friday():
    index = pd.to_datetime(["2021-12-30", "2022-01-03"])
    assert data.missing_days(index).tolist() == [pd.Timestamp("2021-12-31")]


def history(symbol, values, dates):
    return data.PriceHistory(symbol, series(values, dates), "2024-02-01")


def test_combine_uses_the_shared_period():
    a = history("A", [1, 2, 3], ["2024-01-02", "2024-01-03", "2024-01-04"])
    b = history("B", [5, 6], ["2024-01-03", "2024-01-04"])
    assert data.combine([a, b])["A"].tolist() == [2, 3]


def test_combine_rejects_gaps():
    a = history("A", [1, 2, 3], ["2024-01-02", "2024-01-03", "2024-01-04"])
    b = history("B", [5, 6], ["2024-01-02", "2024-01-04"])
    with pytest.raises(DataError, match="2024-01-03"):
        data.combine([a, b])
