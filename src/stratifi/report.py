"""Turn a backtest into a short, honest report with a verdict."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stratifi import metrics
from stratifi.backtest import Backtest
from stratifi.significance import (
    block_bootstrap,
    bonferroni,
    deflated_sharpe,
    t_test,
)

EVIDENCE = "EVIDENCE OF SKILL"
NOT_PROVEN = "NOT PROVEN"
DID_NOT_BEAT = "DID NOT BEAT THE BENCHMARK"
LEVEL = 0.05
SYNTHETIC = "synthetic"
SYNTHETIC_BANNER = "*** SYNTHETIC DATA: made-up prices, not a market result ***"


@dataclass(frozen=True)
class Verdict:
    """The verdict and the numbers behind it."""

    text: str
    t: float
    p_t_test: float
    p_bootstrap: float
    p_corrected: float
    deflated_sharpe: float
    trials: int


def judge(test: Backtest, trial_sharpes: list[float]) -> Verdict:
    """Decide what the evidence supports, after costs and all variants tried.

    - Did not beat the benchmark: grew no faster than the index fund. The gap may
      still be luck, so this does not prove that the strategy is worse.
    - Evidence of skill: grew faster, and the bootstrap p-value is below 5% after
      the Bonferroni correction.
    - Not proven: everything else. This does not mean "no skill".

    The deflated Sharpe ratio is reported next to it but does not decide. In our
    synthetic tests it missed most real signals (docs/synthetic-results.md).
    """
    excess = test.excess
    trials = max(1, len(trial_sharpes))
    t, p_t_test = t_test(excess)
    # More trials need a smaller p-value, which takes more resamples to measure.
    # The fixed seed makes the same data always give the same report.
    p_bootstrap = block_bootstrap(
        excess, np.random.default_rng(0), samples=max(10_000, 400 * trials)
    )
    p_corrected = bonferroni(p_bootstrap, trials)
    faster = metrics.annual_growth(test.result["net"]) > metrics.annual_growth(
        test.benchmark
    )
    if not faster:
        text = DID_NOT_BEAT
    elif p_corrected < LEVEL:
        text = EVIDENCE
    else:
        text = NOT_PROVEN
    deflated = deflated_sharpe(excess, trial_sharpes or [0.0])
    return Verdict(text, t, p_t_test, p_bootstrap, p_corrected, deflated, trials)


def _settings(params: dict) -> str:
    parts = []
    for name, value in params.items():
        if value is None:
            continue
        if name == "variants":
            value = f"{len(value)} tried"
        elif isinstance(value, list):
            value = " ".join(map(str, value))
        parts.append(f"{name.replace('_', ' ')}: {value}")
    return ", ".join(parts)


def format_report(
    test: Backtest, verdict: Verdict, benchmark: str, notes: list[str] | None = None
) -> str:
    """Return the report as plain text."""
    result = test.result
    portfolios = {
        "strategy": result["net"],
        benchmark: test.benchmark,
        "same-share mix": test.mix,
    }

    def row(label: str, function, style: str) -> str:
        cells = "".join(f"{function(r):>15{style}}" for r in portfolios.values())
        return f"  {label:<22}{cells}"

    def sharpe(returns: pd.Series) -> float:
        return metrics.sharpe_ratio(returns, test.cash)

    years = len(result) / metrics.TRADING_DAYS
    exposure = result["exposure"].mean()
    before_costs = metrics.annual_growth(result["gross"])
    cost = before_costs - metrics.annual_growth(result["net"])
    excess = test.excess.mean() * metrics.TRADING_DAYS

    lines = [SYNTHETIC_BANNER] if test.source == SYNTHETIC else []
    lines += [
        f"{test.strategy.name.capitalize()} ({_settings(test.strategy.params)})",
        f"{result.index[0]:%Y-%m-%d} to {result.index[-1]:%Y-%m-%d} "
        f"({years:.1f} years), source: {test.source}",
        "",
        f"VERDICT: {verdict.text}",
        "",
        "After costs" + " " * 13 + "".join(f"{name:>15}" for name in portfolios),
        row("Growth per year", metrics.annual_growth, ".2%"),
        row("Volatility per year", metrics.annualised_volatility, ".2%"),
        row("Sharpe ratio over cash", sharpe, ".2f"),
        row("Maximum drawdown", metrics.max_drawdown, ".2%"),
        "",
        f"  Average share invested {exposure:.0%}; the mix holds that share of "
        f"{benchmark} and the rest in cash.",
        f"  Costs: {test.cost_bps:g} basis points per trade, "
        f"{result['turnover'].sum() / years:.1f}x the portfolio traded per year, "
        f"{cost:.2%} growth lost per year.",
        "",
        f"Could the difference with {benchmark} be luck?",
        f"  Average extra return per year     {excess:>8.2%}",
        f"  t-statistic (simple t-test)       {verdict.t:>8.2f}",
        f"  p-value, t-test                   {verdict.p_t_test:>8.4f}",
        f"  p-value, block bootstrap          {verdict.p_bootstrap:>8.4f}",
        f"  Variants tried (from the log)     {verdict.trials:>8}",
        f"  p-value corrected for variants    {verdict.p_corrected:>8.4f}"
        f"   evidence needs < {LEVEL}",
        f"  Deflated Sharpe ratio             {verdict.deflated_sharpe:>8.4f}"
        "   stricter check, > 0.95 is strong",
    ]
    if (verdict.text == EVIDENCE) and verdict.deflated_sharpe <= 1 - LEVEL:
        lines.append(
            "  The stricter check does not agree: treat this as weak evidence."
        )
    if verdict.text == NOT_PROVEN:
        lines.append("  Not proven is not the same as no skill: the data can't tell.")
    lines += ["", *(f"Note: {note}" for note in notes or [])]
    lines.append("Past results do not predict future results. Not investment advice.")
    return "\n".join(lines)
