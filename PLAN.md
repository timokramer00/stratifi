# Stratifi: project plan

> **Branch note:** on `auto-build`, Claude wrote everything, including the maths marked
> "You" below, at the user's request. The lessons continue on `main`.
> Milestones 0-7 are built. Still open: a real Tiingo download and real-data reports
> (Milestone 7), and an install by someone else. Results of the synthetic checks,
> including one that differs from Milestone 5 below, are in
> `docs/synthetic-results.md`.

## Context

An open-source Python tool that tests whether an investment strategy's results are likely real or luck, after costs and against an index fund. The repo is empty, so this plan sets the scope, the order of work and who does what. It is sized for 4-8 hours a week by someone who knows Python and finance basics but is new to quant finance.

**On approval, the only action is to save this document as `PLAN.md` in the repo root.** No code, installs or commits until you ask to start Milestone 0.

## Decisions

| Topic | Choice |
|---|---|
| Strategies | Timing and rotation rules on a few ETFs |
| Market | US-listed ETFs, USD; SPY total return as the benchmark |
| Data | Tiingo free plan; token in the `TIINGO_API_KEY` environment variable |
| Interface | Python library plus a small CLI |
| Maths | Claude explains and writes failing tests; you implement; Claude reviews |
| Licence | MIT |
| Tooling | `venv` + `pip`, `pyproject.toml`, pandas, numpy, pytest, ruff |

## Rules for every milestone

1. **Baseline first.** An advanced method ships only next to a simple one, with a note on what it adds.
2. **No look-ahead.** A signal using data up to close *t* trades at close *t+1* and first earns the return from *t+1* to *t+2*. A test changes future prices and checks that past signals stay the same.
3. **Log every variant.** Each backtest run is recorded automatically, including failures and abandoned ideas.
4. **Synthetic before real.** No verdict on a real strategy until Milestone 3 passes.
5. **Nothing private in git.** Keys, holdings, downloaded prices and trial logs are git-ignored. Tests use only made-up data, because Tiingo's free plan does not allow sharing its data.
6. **No live trading.** No broker connection or order code.

**Work loop:** Claude explains the concept with a worked example → writes failing tests and an empty function with a docstring → you implement → Claude reviews without rewriting your maths → you explain the result in your own words.

## Milestones

### 0. Project setup
- Claude: `pyproject.toml`, `src/stratifi/`, `tests/`, `.gitignore`, `LICENSE`, short `README.md`, and `CLAUDE.md` holding the rules above.
- You: create a Tiingo account and set the token in your own shell. Never paste it into chat.
- **Done when:** the package installs in a fresh virtual environment, and pytest and ruff run cleanly.

### 1. Prices and basic metrics
- Claude: `data.py` (Tiingo download, local cache, checks for missing days, duplicates and non-positive prices) and `cli.py`.
- You: `metrics.py`
  - simple daily returns from adjusted close (includes dividends and splits)
  - annualised volatility (sample standard deviation × √252)
  - annualised Sharpe ratio, with the risk-free rate as an explicit input. A default of 0 is labelled as such in the output
  - drawdown series and maximum drawdown, counting the starting value as a peak
- Tests: small hand-calculated examples, plus constant prices, too little data, missing values and a loss on day one.
- **Done when:** `stratifi metrics SPY` prints all metrics with the date range, and you can explain each one.

### 2. Honest backtest
- You: portfolio returns from positions, turnover, and costs in basis points per trade.
- Claude: signal timing guard, automatic trial log, and SPY buy-and-hold comparison over identical dates.
- First strategy: a 200-day moving average rule, compared with buy-and-hold and a fixed SPY/cash mix with the same average exposure.
- Add a real cash return series, so time out of the market earns interest.
- **Done when:** the look-ahead test catches a deliberately cheating strategy, and higher costs never improve results.

### 3. Synthetic lab (the gate)
- You: a random price generator, a planted signal of adjustable strength, and a simple t-test on returns in excess of the benchmark.
- Claude: a seeded simulation runner and a summary of results.
- **Done when**, before costs:
  - about 5% of no-skill strategies pass at the 5% level, within simulation error. Rejecting *every* one is not possible at this level
  - a strong planted signal is detected at least 80% of the time
  - detection is reported by signal strength and years of data
- Key lesson: *t* ≈ annual Sharpe × √years. A Sharpe of 0.5 over 10 years gives only about 1.6, so a real edge can still be "not proven".

### 4. Better uncertainty estimates
- You: a block bootstrap, which resamples runs of days to preserve short-term patterns.
- Baseline: the t-test from Milestone 3.
- **Done when:** both are compared on independent and autocorrelated synthetic returns, with false-positive rates shown.

### 5. Correcting for many attempts
- You: Bonferroni correction (baseline), then the deflated Sharpe ratio, using trial counts from the log.
- **Done when:** the best of 100 random strategies usually looks good uncorrected, and is rejected at about the intended rate after correction.

### 6. Out-of-sample testing
- You: a single train/test split (baseline), then walk-forward testing.
- **Done when:** parameters are chosen only on past data, and an overfitted synthetic strategy visibly fails out of sample.

### 7. Real strategies and first release
- Test moving-average and momentum rotation rules on a few ETFs chosen in advance.
- One report per strategy: results after costs, benchmark comparison, uncertainty, number of variants tried, and a verdict of **evidence of skill**, **not proven** or **did not beat the benchmark**.
- **Done when:** someone else can install the tool and run it with their own token, following only the README.

**Later, only if needed:** European ETFs in EUR, CSV import, individual stocks.

## Known limits

- ETFs that exist today are survivors, and well-known rules were found using the same history we will test. The trial log cannot count other people's attempts.
- Adjusted prices are revised after later dividends. Each download therefore records its date, and strategies should not depend on absolute price levels.
- A pass means "hard to explain by luck under these assumptions", not "will make money".

## Verification

Each milestone ends with pytest and ruff passing, its "done when" check demonstrated from the command line, and a check that git tracks no keys or data. For this first step: confirm `PLAN.md` exists and is the only new file.
