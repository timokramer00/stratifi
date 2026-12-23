# Strategy Validator

A Python tool that tests whether an investment strategy's results are likely
real or luck, after costs and against an index fund.

**Status:** early development; it cannot evaluate strategies yet. See
[PLAN.md](PLAN.md) for the milestones.

## Development setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
```

## Data and keys

Price downloads will use your own [Tiingo](https://www.tiingo.com) token, read
from the `TIINGO_API_KEY` environment variable. Never commit keys, holdings or
downloaded prices.

This project is for research and education. It is not investment advice and
does not place trades.
