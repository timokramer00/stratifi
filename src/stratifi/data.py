"""Download, check and cache daily ETF prices from Tiingo.

Downloaded prices are licensed for personal use. They are stored in ``data/``,
which git ignores, and must never be committed or shared.
"""

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

TOKEN_VARIABLE = "TIINGO_API_KEY"
API_URL = "https://api.tiingo.com/tiingo/daily"
DATA_DIR = Path("data")
FIRST_DATE = "1990-01-01"


class DataError(Exception):
    """Prices could not be downloaded, or are not safe to use."""


@dataclass(frozen=True)
class PriceHistory:
    """Adjusted closing prices for one ETF, and when they were downloaded.

    The download date matters: a later dividend changes *all* earlier adjusted
    prices, so two downloads can differ in level (but not in daily returns).
    """

    symbol: str
    prices: pd.Series
    downloaded: str
    warnings: tuple[str, ...] = ()


class _ExchangeHolidays(AbstractHolidayCalendar):
    """Regular full-day closures of the US stock exchanges."""

    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday(
            "Juneteenth",
            month=6,
            day=19,
            start_date="2022-01-01",
            observance=nearest_workday,
        ),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


# One-off closures: Nixon's funeral, September 11, Reagan's funeral, Ford's
# funeral, Hurricane Sandy, Bush's funeral and Carter's funeral.
_SPECIAL_CLOSURES = pd.to_datetime(
    [
        "1994-04-27",
        "2001-09-11",
        "2001-09-12",
        "2001-09-13",
        "2001-09-14",
        "2004-06-11",
        "2007-01-02",
        "2012-10-29",
        "2012-10-30",
        "2018-12-05",
        "2025-01-09",
    ]
)


def missing_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return weekdays without a price that are not known exchange holidays."""
    weekdays = pd.bdate_range(index[0], index[-1])
    holidays = _ExchangeHolidays().holidays(index[0], index[-1])
    return weekdays.difference(index).difference(holidays).difference(_SPECIAL_CLOSURES)


def check_prices(prices: pd.Series) -> tuple[str, ...]:
    """Raise ``DataError`` for unusable prices; return warnings for odd ones."""
    if len(prices) < 2:
        raise DataError("Fewer than two prices.")
    if prices.index.has_duplicates:
        day = prices.index[prices.index.duplicated()][0]
        raise DataError(f"Duplicate date: {day:%Y-%m-%d}.")
    if not prices.index.is_monotonic_increasing:
        raise DataError("Dates are not in order.")
    if prices.isna().any():
        raise DataError(f"Missing price on {prices.index[prices.isna()][0]:%Y-%m-%d}.")
    usable = (prices > 0) & (prices < float("inf"))
    if not usable.all():
        raise DataError(
            f"Price is not a positive number on {prices.index[~usable][0]:%Y-%m-%d}."
        )
    missing = missing_days(prices.index)
    if len(missing) == 0:
        return ()
    examples = ", ".join(f"{day:%Y-%m-%d}" for day in missing[:5])
    return (f"{len(missing)} trading day(s) appear to be missing: {examples}",)


def _clean_symbol(symbol: str) -> str:
    # The symbol becomes part of a URL and a file name, so restrict it strictly.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,14}", symbol):
        raise DataError(f"Not a valid symbol: {symbol!r}.")
    return symbol.upper()


def download(
    symbol: str, token: str, open_url: Callable = urllib.request.urlopen
) -> pd.Series:
    """Download the full adjusted-close history of one ETF."""
    symbol = _clean_symbol(symbol)
    query = urllib.parse.urlencode({"startDate": FIRST_DATE, "format": "json"})
    request = urllib.request.Request(f"{API_URL}/{symbol}/prices?{query}")
    # "Unredirected" means the token is not passed on if Tiingo redirects us.
    request.add_unredirected_header("Authorization", f"Token {token}")
    try:
        with open_url(request, timeout=30) as response:
            rows = json.load(response)
    except urllib.error.HTTPError as error:
        reasons = {
            401: "the token was not accepted",
            403: "the token was not accepted",
            404: "the symbol was not found",
            429: "the request limit was reached; try again later",
        }
        reason = reasons.get(error.code, "unexpected answer")
        raise DataError(
            f"Tiingo returned {error.code} for {symbol}: {reason}."
        ) from None
    except (OSError, ValueError):  # Network trouble, or an answer that isn't JSON.
        raise DataError(f"Could not get prices for {symbol} from Tiingo.") from None
    try:
        dates = pd.to_datetime([row["date"][:10] for row in rows])
        values = [row["adjClose"] for row in rows]
        return pd.Series(values, index=dates, dtype=float, name=symbol)
    except (KeyError, TypeError, ValueError):
        raise DataError(f"Unexpected answer from Tiingo for {symbol}.") from None


def load_prices(
    symbol: str,
    *,
    refresh: bool = False,
    data_dir: Path = DATA_DIR,
    open_url: Callable = urllib.request.urlopen,
) -> PriceHistory:
    """Return prices from the local cache, downloading them if needed.

    A refresh always replaces the whole history. Adding only new days would mix
    prices adjusted on different dates and create false jumps.
    """
    symbol = _clean_symbol(symbol)
    path = data_dir / f"{symbol}.json"
    if path.exists() and not refresh:
        try:
            saved = json.loads(path.read_text())
            prices = pd.Series(saved["prices"], dtype=float, name=symbol)
            prices.index = pd.to_datetime(prices.index)
            downloaded = saved["downloaded"]
        except (KeyError, TypeError, ValueError):
            raise DataError(f"{path} is damaged; use --refresh.") from None
        return PriceHistory(symbol, prices, downloaded, check_prices(prices))

    token = os.environ.get(TOKEN_VARIABLE, "").strip()
    if not token:
        raise DataError(f"Set the {TOKEN_VARIABLE} environment variable first.")
    prices = download(symbol, token, open_url)
    warnings = check_prices(prices)
    downloaded = date.today().isoformat()
    saved = {
        "downloaded": downloaded,
        "prices": {f"{day:%Y-%m-%d}": price for day, price in prices.items()},
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved))
    return PriceHistory(symbol, prices, downloaded, warnings)


def combine(histories: list[PriceHistory]) -> pd.DataFrame:
    """Put several ETFs in one table, over the period when all of them exist."""
    first = max(history.prices.index[0] for history in histories)
    last = min(history.prices.index[-1] for history in histories)
    columns = {h.symbol: h.prices.loc[first:last] for h in histories}
    table = pd.DataFrame(columns)
    if len(table) < 2:
        raise DataError("The ETFs have no shared price history.")
    if table.isna().any().any():
        day = table.index[table.isna().any(axis=1)][0]
        raise DataError(f"Not every ETF has a price on {day:%Y-%m-%d}.")
    return table
