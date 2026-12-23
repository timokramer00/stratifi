"""Command line interface."""

import argparse
import sys
from dataclasses import dataclass

import pandas as pd

from stratifi import lab, metrics
from stratifi.backtest import LookAheadError, daily_sharpe, run_backtest
from stratifi.data import DataError, combine, load_prices
from stratifi.report import SYNTHETIC, SYNTHETIC_BANNER, format_report, judge
from stratifi.strategies import Strategy, momentum_rotation, moving_average
from stratifi.synthetic import demo_prices
from stratifi.trials import TrialLog
from stratifi.walk_forward import choose_on_past

DEMO_CASH_RATE = 0.02
# Chosen before looking at any results: US shares, other developed markets,
# US government bonds and gold.
ROTATION_ETFS = ["SPY", "EFA", "IEF", "GLD"]


def _metrics_command(args: argparse.Namespace) -> None:
    symbol = args.symbol.upper()
    if args.demo:
        print(SYNTHETIC_BANNER)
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


@dataclass(frozen=True)
class _Market:
    prices: pd.DataFrame
    cash: pd.Series
    source: str
    notes: list[str]


def _load_market(args: argparse.Namespace, symbols: list[str]) -> _Market:
    """Load every ETF needed, including the index fund and the cash ETF."""
    wanted = list(dict.fromkeys([*symbols, args.benchmark]))
    if args.demo:
        prices = demo_prices(wanted).loc[args.start : args.end]
        if len(prices) < 2:
            raise ValueError("No demo prices between these dates.")
        rate = metrics.daily_rate(DEMO_CASH_RATE)
        cash = pd.Series(rate, index=prices.index)
        return _Market(prices, cash, SYNTHETIC, [f"cash earns {DEMO_CASH_RATE:.0%}."])
    if args.cash in wanted:
        raise ValueError("The cash ETF cannot also be traded or be the benchmark.")
    histories = [load_prices(s, refresh=args.refresh) for s in [*wanted, args.cash]]
    notes = [f"{h.symbol} downloaded on {h.downloaded}." for h in histories]
    notes += [f"{h.symbol}: {warning}." for h in histories for warning in h.warnings]
    table = combine(histories).loc[args.start : args.end]
    cash = metrics.daily_returns(table[args.cash])
    return _Market(table[wanted], cash, "tiingo", notes)


def _run_and_report(
    strategy: Strategy, market: _Market, args: argparse.Namespace
) -> None:
    log = TrialLog()
    test = _run(strategy, market, args, log)
    variants = log.variants(market.source)
    verdict = judge(test, [v["excess_daily_sharpe"] for v in variants])
    notes = [*market.notes, f"every run is recorded in {log.path}."]
    print(format_report(test, verdict, args.benchmark, notes))


def _run(strategy, market, args, log):
    return run_backtest(
        strategy,
        market.prices,
        market.cash,
        benchmark=args.benchmark,
        cost_bps=args.cost_bps,
        source=market.source,
        log=log,
        chosen_end=args.end,
    )


def _make_strategy(args: argparse.Namespace, value: int) -> Strategy:
    if args.rule == "moving-average":
        return moving_average(args.symbols[0], value)
    return momentum_rotation(args.symbols, value)


def _backtest_command(args: argparse.Namespace) -> None:
    market = _load_market(args, args.symbols)
    _run_and_report(_make_strategy(args, args.days), market, args)


def _walk_forward_command(args: argparse.Namespace) -> None:
    market = _load_market(args, args.symbols)
    variants = [_make_strategy(args, days) for days in args.days]
    log = TrialLog()
    print("Each setting over the whole history. The best one was found with")
    print("hindsight, so do not judge the rule by this table:")
    for days, variant in zip(args.days, variants, strict=True):
        test = _run(variant, market, args, log)
        sharpe = daily_sharpe(test.excess) * metrics.TRADING_DAYS**0.5
        growth = metrics.annual_growth(test.result["net"])
        print(f"  {days:>4} days: {growth:>7.2%} per year, excess Sharpe {sharpe:.2f}")
    for test_days in (None, metrics.TRADING_DAYS):
        chosen = choose_on_past(
            variants,
            market.cash,
            cost_bps=args.cost_bps,
            train_days=args.train_years * metrics.TRADING_DAYS,
            test_days=test_days,
        )
        print("\n" + "=" * 70)
        _run_and_report(chosen, market, args)


def _trials_command(args: argparse.Namespace) -> None:
    log = TrialLog()
    records = log.records()
    print(f"{len(records)} runs in {log.path}")
    for source in sorted({r["config"]["source"] for r in records}):
        failed = sum(
            r["status"] == "failed" and r["config"]["source"] == source for r in records
        )
        print(
            f"  {source}: {len(log.variants(source))} different variants completed, "
            f"{failed} failed runs"
        )


def _lab_command(args: argparse.Namespace) -> None:
    experiment = {
        "gate": lab.gate,
        "bootstrap": lab.bootstrap_comparison,
        "selection": lab.selection_comparison,
        "overfitting": lab.overfitting,
    }[args.experiment]
    options = {
        name: getattr(args, name)
        for name in ("simulations", "seed")
        if getattr(args, name) is not None
    }
    if options.get("simulations", 2) < 2:
        raise ValueError("Use at least 2 simulations.")
    print("Made-up markets, before costs. This takes up to a few minutes.")
    result = experiment(**options)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if args.experiment == "gate":
        count = options.get("simulations", lab.GATE_SIMULATIONS)
        checks = lab.gate_checks(result, count)
        for name, passed in checks.items():
            print(f"{'PASS' if passed else 'FAIL'}  {name}")
        if not all(checks.values()):
            raise ValueError("The gate failed: do not trust any verdict.")


def _add_data_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start", help="first date to use, YYYY-MM-DD")
    parser.add_argument("--end", help="last date to use, YYYY-MM-DD")
    parser.add_argument("--refresh", action="store_true", help="download again")
    parser.add_argument("--demo", action="store_true", help="use made-up prices")


def _add_rules(parser: argparse.ArgumentParser, several: bool) -> None:
    """Add the two trading rules, with one setting or several to choose from."""
    rules = parser.add_subparsers(dest="rule", required=True, metavar="rule")
    for name, text, symbols, one, many in (
        (
            "moving-average",
            "hold an ETF while it is above its average",
            ["SPY"],
            200,
            [50, 100, 150, 200, 250],
        ),
        (
            "rotation",
            "hold the ETF that rose most, chosen monthly",
            ROTATION_ETFS,
            252,
            [63, 126, 189, 252],
        ),
    ):
        rule = rules.add_parser(name, help=text, description=text)
        if name == "rotation":
            rule.add_argument("--symbols", nargs="+", type=str.upper, default=symbols)
        else:
            rule.add_argument(
                "--symbol",
                dest="symbols",
                nargs=1,
                type=str.upper,
                default=symbols,
            )
        if several:
            rule.add_argument("--days", nargs="+", type=int, default=many)
            rule.add_argument("--train-years", type=int, default=5)
        else:
            rule.add_argument("--days", type=int, default=one, help="days to look back")
        rule.add_argument("--cost-bps", type=float, default=5.0, help="cost per trade")
        rule.add_argument("--benchmark", type=str.upper, default="SPY")
        rule.add_argument("--cash", type=str.upper, default="BIL", help="T-bill ETF")
        _add_data_options(rule)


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

    backtest = commands.add_parser("backtest", help="test one strategy")
    backtest.set_defaults(run=_backtest_command)
    _add_rules(backtest, several=False)

    walk = commands.add_parser(
        "walk-forward", help="choose settings on past data, then test them"
    )
    walk.set_defaults(run=_walk_forward_command)
    _add_rules(walk, several=True)

    command = commands.add_parser("trials", help="count the variants tried so far")
    command.set_defaults(run=_trials_command)

    command = commands.add_parser("lab", help="test this tool on made-up markets")
    command.add_argument(
        "experiment", choices=["gate", "bootstrap", "selection", "overfitting"]
    )
    command.add_argument("--simulations", type=int)
    command.add_argument("--seed", type=int)
    command.set_defaults(run=_lab_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (DataError, LookAheadError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
