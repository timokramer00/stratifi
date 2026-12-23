# Stratifi

Tests whether an ETF strategy's results are likely real or luck, after costs and
against SPY. Read `PLAN.md` for milestones and decisions; work on one at a time.

## This branch (`auto-build`)

The user asked Claude to build the whole project on this branch, including the core
maths, so "Who does what" below does not apply here. The lessons, where the user
writes the maths, continue separately on `main`. Do not merge without being asked.

## Who does what

- The user writes the core maths (metrics, returns, costs, statistics). Do not
  implement or rewrite it, even to make a test pass, unless they explicitly ask.
- For each maths function: explain the concept with a worked example, write
  failing tests and a stub with a docstring, then stop and let the user implement.
- When reviewing, point to the problem and give a hint before giving a solution.
- Claude writes the plumbing: data loading, CLI, trial log, simulation runner.
- The user is new to quant finance: define each term on first use.

## Rules

- Compare every advanced method with a simple baseline.
- No look-ahead: a signal using data up to close t trades at close t+1 and first
  earns the return from t+1 to t+2.
- Log every strategy variant run, including failures.
- No verdict on a real strategy until the synthetic checks (Milestone 3) pass.
- Never commit API keys, holdings, downloaded prices or trial logs. Tests use
  made-up data only. Never print or ask for the `TIINGO_API_KEY` value.
- No live trading, broker connections or order code.

## Commands

Run from the repo root:

- Install: `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`
- Test: `.venv/bin/pytest`
- Lint: `.venv/bin/ruff check .`
- Format: `.venv/bin/ruff format .`
