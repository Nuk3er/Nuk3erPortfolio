# Nuk3erPortfolio

Research scaffold for a multi-agent Polymarket / ETH paper-trading prototype.

> **Paper trading only.** This repository does not place real orders, sign
> transactions, or hold funds. It reads public market data and logs what
> trades it *would* hypothetically make. Nothing here is a forecast,
> recommendation, or claim of profit.

## What's in the box (Phase 1)

The current MVP is the **live data feed** — an async loop that fans out two
public-API calls per tick and writes a JSONL record:

- ETH/USDT top-of-book from Binance public REST.
- Polymarket CLOB orderbook for every outcome of a configured market.

Future phases (`src/sim/`, `src/agents/`, `src/paper/`, `src/backtest/`) are
scaffolded as stubs that raise `NotImplementedError`. Their planned roles:

| Phase | Module          | Purpose                                                       |
| ----- | --------------- | ------------------------------------------------------------- |
| 2     | `src/sim/`      | "MiroFish" Monte Carlo / GBM ETH-price simulator.             |
| 3     | `src/agents/`   | Six Gemini-powered agents (free tier) that vote on each tick. |
| 4     | `src/paper/`    | Paper-fill ledger and P&L tracking.                           |
| 5     | `src/backtest/` | Historical replay of `logs/ticks-*.jsonl` through the swarm.  |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set POLYMARKET_MARKET_SLUG to an open ETH-price market slug
# (find one at https://polymarket.com/markets/crypto and copy the URL slug)
```

## Run the live feed

```bash
python -m src.main
```

Each tick prints a JSON line to stdout and appends it to
`logs/ticks-YYYY-MM-DD.jsonl` (UTC date). Stop with `Ctrl-C`.

## Tests

```bash
pytest -m "not live"   # offline, hits no network
pytest                 # also runs live tests against Binance + Polymarket
```

## Data sources

- Binance public REST: <https://binance-docs.github.io/apidocs/spot/en/>
- Polymarket Gamma + CLOB: <https://docs.polymarket.com/>

No API keys are required for either feed in Phase 1. `GEMINI_API_KEY` in
`.env.example` is reserved for Phase 3 and is ignored by the current code.

## Disclaimer

This is research code. It is **not** investment advice, not a trading
strategy, and not connected to any real wallet. Treat any P&L numbers it
eventually produces as bookkeeping on synthetic fills, not as evidence of an
edge.
