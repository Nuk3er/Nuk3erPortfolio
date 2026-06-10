# Nuk3erPortfolio

Research scaffold for a multi-agent Polymarket / ETH paper-trading prototype.

> **Paper trading only.** This repository does not place real orders, sign
> transactions, or hold funds. It reads public market data and logs what
> trades it *would* hypothetically make. Nothing here is a forecast,
> recommendation, or claim of profit.

## What's in the box

Phase 1 is the **live data feed** — an async loop that fans out two
public-API calls per tick and writes a JSONL record:

- ETH/USDT top-of-book from Binance public REST.
- Polymarket CLOB orderbook for every outcome of a configured market.

The later phases build on that log:

| Phase | Module          | Status   | Purpose                                                       |
| ----- | --------------- | -------- | ------------------------------------------------------------- |
| 2     | `src/sim/`      | **done** | "MiroFish" Monte Carlo / GBM ETH-price simulator.             |
| 3     | `src/agents/`   | **done** | Six Gemini-powered agents (free tier) that vote on demand.    |
| 4     | `src/paper/`    | **done** | Paper-fill ledger and P&L tracking.                           |
| 5     | `src/backtest/` | **done** | Historical replay of `logs/ticks-*.jsonl` through the swarm.  |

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

## MiroFish simulator (Phase 2)

Reads every `logs/ticks-*.jsonl` you've collected, fits drift/vol from the ETH
mid-price log returns, and runs a Geometric Brownian Motion Monte Carlo to
produce a forward distribution.

```bash
python -m src.sim --horizon 86400 --threshold 3500 --threshold 4000 --paths 10000
```

Output is a single JSON blob with the fitted GBM parameters (per-second and
annualized), terminal-price quantiles, and `P(S_T > threshold)` for each
threshold you pass. Repeat `--threshold` to score multiple Polymarket
strike-style markets in one run.

This is intentionally simple: GBM, not stochastic vol; MLE-style fit, not
Bayesian; no microstructure adjustments. Treat the output as a sanity check,
not a forecast.

## Six-agent Gemini swarm (Phase 3)

Five role agents — `momentum`, `mean_reversion`, `orderbook`, `sentiment`,
`risk` — vote independently on the same observation. A sixth `arbitrator`
agent then sees all five votes and produces the final swarm decision.

```bash
# 1. Get a free key at https://aistudio.google.com/app/apikey, paste into .env
# 2. Run one round (six Gemini calls):
python -m src.agents --threshold 3500 --threshold 4000 --horizon 86400
```

Output is a JSON blob with each role's `{action, confidence, rationale}`,
the arbitrator's final vote, and the full observation.

**Why on-demand, not per-tick.** Gemini Flash's free tier is ~10 RPM. Six
calls per round means a round costs ~36 seconds of free-tier budget at
peak rate; running every 5-second tick would saturate the limit
immediately. Schedule rounds at a sensible cadence (e.g. every few
minutes) or trigger them on a price-move threshold.

**Default model:** `gemini-2.5-flash`. Override with `--model` if you have
quota for `gemini-2.5-pro`.

**Stub-friendly.** `AgentSwarm(client)` accepts any object exposing
`generate_vote(system, user) -> dict`. Tests in `tests/test_agents.py`
inject a fake client; no network or API key needed for `pytest`.

## Paper-fill ledger (Phase 4)

Pure-Python state machine that simulates Polymarket fills by walking the
CLOB book. State persists to `state/paper.json` (snapshot) and
`state/trades.jsonl` (append-only audit log). Both are gitignored.

```bash
python -m src.paper status                          # show cash + positions
python -m src.paper buy --outcome Yes --usdc 25     # paper market buy
python -m src.paper sell --outcome Yes --shares 50  # paper market sell
python -m src.paper mark                            # MTM against current books
python -m src.paper settle --winner Yes             # resolve at $1/winning share
python -m src.paper reset --yes                     # wipe state
```

Defaults to $1,000 starting USDC; fees default to 0 bps and are
configurable per Ledger. Long-only, market-orders-only by design --
limit orders and shorts are out of scope for this prototype.

The fill walker (`fill_market_buy` / `fill_market_sell` in
`src/paper/ledger.py`) is pure: feed it a sorted list of
`(price, size)` tuples plus a budget or share target and it returns the
exact average fill price. Tests assert exact values across single-level,
multi-level walk, and fee-reserved cases.

## Backtest replay (Phase 5)

Replays your collected `logs/ticks-*.jsonl` through a swarm and the Phase-4
paper ledger, producing decisions, fills, an equity curve, and a final
mark-to-market — entirely offline.

```bash
python -m src.backtest --every 300 --usdc 25 --threshold 3500
```

By default decisions come from `HeuristicSwarm`, a deterministic rule-based
stand-in for the Gemini swarm: the same five roles (momentum,
mean-reversion, orderbook, sentiment, risk) implemented as plain
arithmetic, plus a majority-vote arbitrator honoring the same risk-veto
rule. No API key, no rate limits, reproducible runs — and a baseline the
real swarm has to beat. Pass `--gemini` (optionally `--model`,
`--round-sleep 36`) to replay through the real six-agent swarm instead;
each decision then costs six Gemini calls.

Honesty notes:

- **No look-ahead.** Each observation is built only from ticks at or before
  the decision timestamp; MiroFish is re-fit on that prefix every round.
- **Optimistic fills.** Tick logs store top-of-book without level sizes, so
  fills assume unlimited depth at best bid/ask. Real fills on size would be
  worse.
- **Fixed trading rule.** `buy_yes`/`buy_no` stakes a fixed `--usdc` amount
  on that side (closing any opposite-side holding first); `hold` does
  nothing; a stake that exceeds remaining cash is skipped, not resized.

The backtest never touches `state/paper.json` — it runs against a fresh
in-memory ledger each time.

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
