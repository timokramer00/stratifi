# Stratifi

A Python tool that tests whether an ETF strategy's results are likely real or
luck, after costs and against an index fund.

**Status:** complete and tested on made-up data. It has **not yet been run on real
prices**, so it contains no claims about real strategies.

## Install

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Try it without an account

`--demo` uses made-up prices and labels every result as synthetic.

```bash
stratifi metrics SPY --demo
stratifi backtest moving-average --demo
stratifi walk-forward rotation --demo
```

## Use real prices

1. Create a free account at [Tiingo](https://www.tiingo.com) and copy your token.
2. Set it in your terminal. Paste the token at the hidden prompt, so that it stays
   out of your shell history:
   ```bash
   read -rs TIINGO_API_KEY && export TIINGO_API_KEY
   ```
3. Run any command from the project folder, without `--demo`:
   ```bash
   stratifi metrics SPY --risk-free 0.02
   stratifi backtest moving-average --symbol SPY --days 200 --cost-bps 5
   stratifi backtest rotation --symbols SPY EFA IEF GLD --days 252
   stratifi walk-forward moving-average --days 50 100 150 200 250
   stratifi trials
   ```

Prices are saved in `data/`; add `--refresh` to download them again. Cash earns the
return of BIL, a Treasury bill ETF that started in 2007, so backtests cannot start
earlier. Tiingo's free plan is for personal use: never share or commit its data.

## Read the verdict

| Verdict | Meaning |
|---|---|
| Evidence of skill | Grew faster than the index fund, and luck is an unlikely explanation |
| Not proven | Grew faster, but it could be luck. Common even for good strategies |
| Did not beat the benchmark | Grew no faster than the index fund; the gap may still be luck |

The report compares three portfolios over the same dates: the strategy, the index
fund, and a mix of index fund and cash with the same average share invested.

**Every run is recorded** in `trials/trials.jsonl`. The more variants you try, the
stronger the evidence must be. Deleting that file, or not counting ideas you tried
elsewhere, makes the verdict too optimistic. Always run from the same folder, or
the count starts again.

## How it avoids fooling you

- **No look-ahead:** a signal from today's close is traded at tomorrow's close. Each
  backtest also changes future prices and checks that past signals stay the same.
- **Luck:** a block bootstrap, next to a simple t-test, corrected for the number of
  variants (Bonferroni). The deflated Sharpe ratio is a stricter second opinion.
- **Overfitting:** `walk-forward` chooses settings using past data only, next to a
  simple single split.
- **The tool is tested too:** see
  [docs/synthetic-results.md](docs/synthetic-results.md), or run `stratifi lab gate`.

## Limits

- Today's ETFs are survivors, and well-known rules were discovered in the same
  history you test them on.
- Beating the index can also come from taking more risk. Compare volatility and
  drawdown before calling it skill.
- Costs are one fixed percentage per trade. Taxes are ignored.
- "Evidence" means hard to explain by luck under these assumptions, not "will make
  money".

## Development

```bash
pytest
ruff check .
ruff format --check .
```

See [PLAN.md](PLAN.md) for the milestones. This project is for research and
education. It is not investment advice and does not place trades.
