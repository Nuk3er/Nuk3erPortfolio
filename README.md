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

Only `src/backtest/` remains a stub that raises `NotImplementedError`:

| Phase | Module           | Status   | Purpose                                                          |
| ----- | ---------------- | -------- | ---------------------------------------------------------------- |
| 2     | `src/sim/`       | **done** | "MiroFish" Monte Carlo / GBM ETH-price simulator.                |
| 3     | `src/agents/`    | **done** | Six Gemini-powered agents (free tier) that vote on demand.       |
| 4     | `src/paper/`     | **done** | Paper-fill ledger and P&L tracking.                              |
| 5     | `src/backtest/`  | stub     | Historical replay of `logs/ticks-*.jsonl` through the swarm.     |
| 6     | `src/learn/`     | **done** | Self-learning: votes scored vs realized moves, adaptive weights. |
| 7     | `src/autopilot/` | **done** | Unattended rounds; runs hourly in GitHub Actions with the PC off. |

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

## Self-learning weights (Phase 6)

Every autopilot round files a prediction record: each role's vote plus the
YES mid at decision time. One resolution horizon later (default 1 h, see
`AUTOPILOT_RESOLVE_SEC`) the record is scored against the realized YES-mid
move:

- `buy_yes` / `buy_no` pay ±1 × confidence by direction (moves inside a
  ±0.005 deadband count as flat);
- `hold` earns +0.5 × confidence inside the deadband, −0.25 × outside it.

Scores drive a per-role multiplicative-weights update
(`w *= exp(0.35 × score)`, clamped to [0.25, 4]) persisted in
`state/weights.json` alongside an EWMA hit-rate. The learned weights feed
back into the bot twice:

1. **Position sizing** — ticket = 5% of cash × arbitrator confidence ×
   (0.5 + reliability-weighted tally margin), capped at 10% of cash,
   minimum $5.
2. **The arbitrator's prompt** — it sees each role's weight, hit-rate and
   sample count via a `swarm_track_record` section in the observation.

The learning signal is short-horizon mid direction: noisy and
regime-dependent. Treat the weights as an adaptive prior, not evidence of
edge.

## Autopilot (Phase 7) — runs while your PC is off

One round = log a tick → score due predictions (Phase 6) → swarm vote with
the track record injected → paper trade (rotating out of an opposite-side
position first) → mark-to-market → persist. Guardrails: a drawdown circuit
breaker stops new trades below 50% of starting cash, minimum ticket,
per-trade cap, and it is paper-only by construction (Phase 4 ledger).

```bash
python -m src.autopilot round             # one round (cron entrypoint)
python -m src.autopilot loop --every 900  # VPS mode: a round every 15 min
python -m src.autopilot status            # weights, pending, ledger, last rounds
```

Without `GEMINI_API_KEY` (or with `--no-llm`) a round still logs the tick,
resolves predictions and marks-to-market — it just opens no trades.

### Free 24/7 hosting via GitHub Actions

`.github/workflows/autopilot.yml` runs one round per hour and commits
`state/` + `logs/` to a `bot-state` branch (created automatically on the
first run). Setup:

1. Get this code onto the repo's **default branch** — GitHub only triggers
   scheduled workflows from there.
2. *Settings → Secrets and variables → Actions*: add a secret
   `GEMINI_API_KEY`; under *Variables* add `POLYMARKET_MARKET_SLUG`.
3. *Actions* tab → `autopilot` → *Run workflow* to smoke-test one round.

Watch it from anywhere: each run's JSON summary is in the Actions log, and
the `bot-state` branch always holds the live `state/rounds.jsonl`,
`state/weights.json` and ledger. Pull it locally with:

```bash
git fetch origin bot-state
git checkout origin/bot-state -- state logs   # overwrites local state/
python -m src.autopilot status
```

Notes:

- Hourly = 24 rounds × 6 calls = 144 Gemini requests/day, inside the free
  tier's daily budget; don't crank the cron much past every 30 minutes.
- MiroFish needs ~30 ticks to fit, so its observation section reports
  `available: false` for roughly the first 30 hours; the swarm votes
  without it until then.
- GitHub pauses cron schedules in repos with ~60 days of no activity; the
  Actions tab shows a one-click re-enable.
- When the market resolves, settle and repoint:
  `python -m src.paper settle --winner Yes`, then update
  `POLYMARKET_MARKET_SLUG` to a fresh slug.

### Alternative: a tiny VPS

For tighter cadence plus the continuous 5-second feed, run the loop under
systemd on any always-on box:

```ini
# /etc/systemd/system/autopilot.service
[Unit]
Description=Polymarket paper autopilot
After=network-online.target

[Service]
WorkingDirectory=/opt/Nuk3erPortfolio
EnvironmentFile=/opt/Nuk3erPortfolio/.env
ExecStart=/opt/Nuk3erPortfolio/.venv/bin/python -m src.autopilot loop --every 900
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Optionally run `python -m src.main` as a second unit for per-tick data.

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
