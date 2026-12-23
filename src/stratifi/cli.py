"""Command line interface."""

import argparse
import sys

from stratifi import metrics
from stratifi.data import DataError, load_prices
from stratifi.synthetic import demo_prices

DEMO_BANNER = "*** SYNTHETIC DATA: made-up prices, not a market result ***"


def _metrics_command(args: argparse.Namespace) -> None:
    symbol = args.symbol.upper()
    if args.demo:
        print(DEMO_BANNER)
        prices = demo_prices([symbol])[symbol]
    else:
        history = load_prices(symbol, refresh=args.refresh)
        prices = history.prices
        for warning in history.warnings:
            print(f"Warning: {warning}", file=sys.stderr)
        print(f"Prices downloaded: {history.downloaded}")
    prices = prices.loc[args.start : args.end]
    returns = metrics.daily_returns(prices)
    note = " (default: cash earns nothing)" if args.risk_free == 0 else ""
    print(f"{symbol}  {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
    print(f"  Daily returns         {len(returns):>8}")
    print(f"  Growth per year       {metrics.annual_growth(returns):>8.2%}")
    print(f"  Volatility per year   {metrics.annualised_volatility(returns):>8.2%}")
    print(
        f"  Sharpe ratio          {metrics.sharpe_ratio(returns, args.risk_free):8.2f}"
    )
    print(f"  Maximum drawdown      {metrics.max_drawdown(returns):>8.2%}")
    print(f"  Risk-free rate used   {args.risk_free:>8.2%}{note}")


def _add_data_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start", help="first date to use, YYYY-MM-DD")
    parser.add_argument("--end", help="last date to use, YYYY-MM-DD")
    parser.add_argument("--refresh", action="store_true", help="download again")
    parser.add_argument("--demo", action="store_true", help="use made-up prices")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stratifi", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    command = commands.add_parser("metrics", help="return and risk of one ETF")
    command.add_argument("symbol")
    command.add_argument(
        "--risk-free", type=float, default=0.0, help="yearly rate, 0.03 means 3%%"
    )
    _add_data_options(command)
    command.set_defaults(run=_metrics_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (DataError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
