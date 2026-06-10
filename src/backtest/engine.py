"""Phase 5: historical backtest replay.

Replays the tick JSONL written by `src.main` through a swarm decision
function and a Phase-4 paper Ledger, producing decisions, fills, an
equity curve, and a final mark-to-market.

Honesty constraints:
  * No look-ahead: each observation is built only from ticks at or
    before the decision timestamp; MiroFish is re-fit on that prefix.
  * Optimistic fills: tick logs store top-of-book without level sizes,
    so fills assume unlimited depth at best bid/ask. Real fills on size
    would be worse.
  * Bookkeeping on synthetic fills, not evidence of an edge.

Public API:
    Backtester                 replay loop
    BacktestResult, Decision   result dataclasses
    load_ticks                 read + sort logs/ticks-*.jsonl
    build_observation          observation snapshot from a history prefix
    outcome_for_action         map buy_yes / buy_no onto outcome labels
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from src.agents.swarm import SwarmResult
from src.paper.ledger import Ledger
from src.sim.mirofish import (
    DEFAULT_LOG_DIR,
    fit_gbm_params,
    prob_above,
    quantiles,
    simulate_paths,
)

# Tick logs carry best bid/ask without sizes, so synthetic books expose a
# single effectively bottomless level at top-of-book.
SYNTHETIC_LEVEL_SIZE = 1e12

# Below this many ETH ticks a GBM fit is mostly noise; mirror src.agents.payload.
MIN_TICKS_FOR_MIROFISH = 30


# ---------- tick loading -----------------------------------------------------

def load_ticks(log_dir: Path | str = DEFAULT_LOG_DIR) -> list[dict]:
    """Load every record from ticks-*.jsonl under log_dir, sorted by ts.

    Skips lines that aren't JSON objects or lack a numeric "ts".
    """
    log_dir = Path(log_dir)
    ticks: list[dict] = []
    if not log_dir.exists():
        return ticks
    for path in sorted(log_dir.glob("ticks-*.jsonl")):
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                try:
                    record["ts"] = float(record["ts"])
                except (KeyError, TypeError, ValueError):
                    continue
                ticks.append(record)
    ticks.sort(key=lambda r: r["ts"])
    return ticks


def _eth_mid(tick: dict) -> float | None:
    eth = tick.get("eth")
    if not isinstance(eth, dict):
        return None
    try:
        mid = float(eth.get("mid"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(mid) or mid <= 0:
        return None
    return mid


def _books_from_tick(tick: dict) -> dict[str, dict] | None:
    """Extract the outcome -> top-of-book map, or None if any book errored."""
    pm = tick.get("polymarket")
    if not isinstance(pm, dict):
        return None
    books = pm.get("books")
    if not isinstance(books, dict) or not books:
        return None
    for book in books.values():
        if not isinstance(book, dict) or "token_id" not in book:
            return None
    return books


def outcome_for_action(outcomes: list[str], action: str) -> str | None:
    """Map buy_yes / buy_no onto outcome labels.

    Prefers a case-insensitive "Yes"/"No" match; markets with other labels
    (e.g. ["Up", "Down"]) fall back to list order, which Polymarket keeps
    YES-side first.
    """
    want = "yes" if action == "buy_yes" else "no"
    for outcome in outcomes:
        if outcome.strip().lower() == want:
            return outcome
    idx = 0 if action == "buy_yes" else 1
    return outcomes[idx] if len(outcomes) > idx else None


# ---------- observation building ---------------------------------------------

# These mirror src.agents.payload but operate on an explicit history prefix
# instead of re-reading the whole log directory, which at replay time would
# leak future ticks into the observation.

def _recent_eth_summary(ts: np.ndarray, mids: np.ndarray, window: int = 60) -> dict[str, Any]:
    if mids.size == 0:
        return {"available": False, "reason": "no usable ticks before decision"}
    tail_ts = ts[-window:]
    tail_mid = mids[-window:]
    return {
        "available": True,
        "n_ticks": int(tail_mid.size),
        "first_mid": float(tail_mid[0]),
        "last_mid": float(tail_mid[-1]),
        "min_mid": float(np.min(tail_mid)),
        "max_mid": float(np.max(tail_mid)),
        "mean_mid": float(np.mean(tail_mid)),
        "std_mid": float(np.std(tail_mid, ddof=1)) if tail_mid.size > 1 else 0.0,
        "span_seconds": float(tail_ts[-1] - tail_ts[0]) if tail_ts.size > 1 else 0.0,
    }


def _mirofish_summary(
    ts: np.ndarray,
    mids: np.ndarray,
    horizon_sec: float,
    thresholds: list[float],
    n_paths: int = 2_000,
    rng_seed: int | None = 0,
) -> dict[str, Any]:
    if mids.size < MIN_TICKS_FOR_MIROFISH:
        return {"available": False, "reason": f"only {int(mids.size)} usable ticks"}
    params = fit_gbm_params(ts, mids)
    s0 = float(mids[-1])
    paths = simulate_paths(s0, params, horizon_sec, n_paths=n_paths, rng_seed=rng_seed)
    return {
        "available": True,
        "s0": s0,
        "horizon_sec": horizon_sec,
        "params": {
            "mu_per_sec": params.mu_per_sec,
            "sigma_per_sec": params.sigma_per_sec,
            "n_samples": params.n_samples,
            **params.annualized(),
        },
        "quantiles": quantiles(paths, [0.05, 0.5, 0.95]),
        "prob_above": {float(t): prob_above(paths, t) for t in thresholds},
    }


def build_observation(
    eth_ts: np.ndarray,
    eth_mids: np.ndarray,
    tick: dict,
    books: dict[str, dict],
    horizon_sec: float,
    thresholds: list[float],
    *,
    eth_window: int = 60,
    mirofish_paths: int = 2_000,
    rng_seed: int | None = 0,
) -> dict[str, Any]:
    """Assemble one observation snapshot from history up to (and incl.) `tick`.

    Same shape as src.agents.payload.build_observation so the swarm prompts
    transfer, plus a "backtest_ts" marker flagging it as a replay.
    """
    pm = tick.get("polymarket") or {}
    return {
        "polymarket": {
            "slug": pm.get("slug", ""),
            "question": pm.get("question", ""),
            "outcomes": list(books.keys()),
            "books": books,
        },
        "eth_spot_now": tick.get("eth"),
        "eth_recent": _recent_eth_summary(eth_ts, eth_mids, window=eth_window),
        "mirofish": _mirofish_summary(
            eth_ts, eth_mids, horizon_sec, thresholds,
            n_paths=mirofish_paths, rng_seed=rng_seed,
        ),
        "thresholds": thresholds,
        "horizon_sec": horizon_sec,
        "backtest_ts": tick["ts"],
    }


# ---------- results ----------------------------------------------------------

@dataclass
class Decision:
    ts: float
    action: str
    confidence: float
    rationale: str
    executed: bool
    reason: str | None = None      # why not executed: hold / insufficient_cash / ...
    fill: dict | None = None       # the buy, as asdict(Fill)
    flip_fill: dict | None = None  # opposite-side sale that preceded the buy


@dataclass
class BacktestResult:
    n_ticks: int
    n_decisions: int
    n_fills: int
    decisions: list[Decision]
    equity_curve: list[dict]       # [{"ts", "equity"}, ...] one point per decision
    final_mark: dict
    fills: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_ticks": self.n_ticks,
            "n_decisions": self.n_decisions,
            "n_fills": self.n_fills,
            "decisions": [asdict(d) for d in self.decisions],
            "equity_curve": self.equity_curve,
            "final_mark": self.final_mark,
            "fills": self.fills,
        }


# ---------- backtester -------------------------------------------------------

class Backtester:
    """Replay time-ordered ticks through a swarm decision function.

    vote_fn maps an observation dict to a SwarmResult: pass
    `AgentSwarm(client).vote` for the Gemini swarm or
    `HeuristicSwarm().vote` for the offline baseline.

    Trading rule (fixed by design): the arbitrator's `buy_yes` / `buy_no`
    stakes `usdc_per_trade` on that side after closing any opposite-side
    holding; `hold` does nothing. A decision whose stake exceeds remaining
    cash is skipped, not resized.
    """

    def __init__(
        self,
        vote_fn: Callable[[dict[str, Any]], SwarmResult],
        *,
        decide_every_sec: float = 300.0,
        usdc_per_trade: float = 25.0,
        starting_cash: float = 1_000.0,
        fee_bps: float = 0.0,
        horizon_sec: float = 86_400.0,
        thresholds: Iterable[float] = (),
        eth_window: int = 60,
        mirofish_paths: int = 2_000,
        rng_seed: int | None = 0,
    ):
        if decide_every_sec <= 0:
            raise ValueError(f"decide_every_sec must be > 0, got {decide_every_sec}")
        if usdc_per_trade <= 0:
            raise ValueError(f"usdc_per_trade must be > 0, got {usdc_per_trade}")
        self.vote_fn = vote_fn
        self.decide_every_sec = decide_every_sec
        self.usdc_per_trade = usdc_per_trade
        self.starting_cash = starting_cash
        self.fee_bps = fee_bps
        self.horizon_sec = horizon_sec
        self.thresholds = [float(t) for t in thresholds]
        self.eth_window = eth_window
        self.mirofish_paths = mirofish_paths
        self.rng_seed = rng_seed

    def replay(self, ticks: Iterable[dict]) -> BacktestResult:
        """Run the replay. Ticks must be time-ordered (load_ticks handles this)."""
        ledger = Ledger(
            cash=self.starting_cash,
            starting_cash=self.starting_cash,
            fee_bps=self.fee_bps,
        )
        eth_ts: list[float] = []
        eth_mids: list[float] = []
        decisions: list[Decision] = []
        equity_curve: list[dict] = []
        last_mids: dict[tuple[str, str], float] = {}
        last_decision_ts: float | None = None
        n_ticks = 0
        decision_idx = 0

        for tick in ticks:
            try:
                ts = float(tick["ts"])
            except (KeyError, TypeError, ValueError):
                continue
            n_ticks += 1

            mid = _eth_mid(tick)
            if mid is not None:
                eth_ts.append(ts)
                eth_mids.append(mid)

            books = _books_from_tick(tick)
            if books:
                slug = (tick.get("polymarket") or {}).get("slug", "")
                for outcome, book in books.items():
                    if book.get("mid") is not None:
                        last_mids[(slug, outcome)] = float(book["mid"])

            due = last_decision_ts is None or ts - last_decision_ts >= self.decide_every_sec
            if not (due and books):
                continue
            last_decision_ts = ts

            seed = self.rng_seed + decision_idx if self.rng_seed is not None else None
            obs = build_observation(
                np.asarray(eth_ts), np.asarray(eth_mids), tick, books,
                self.horizon_sec, self.thresholds,
                eth_window=self.eth_window,
                mirofish_paths=self.mirofish_paths,
                rng_seed=seed,
            )
            result = self.vote_fn(obs)
            decisions.append(self._execute(ledger, tick, books, result.final, ts))
            decision_idx += 1

            mids_now = {
                ((tick.get("polymarket") or {}).get("slug", ""), outcome): float(book["mid"])
                for outcome, book in books.items()
                if book.get("mid") is not None
            }
            equity_curve.append({"ts": ts, "equity": ledger.mark(mids_now)["equity"]})

        return BacktestResult(
            n_ticks=n_ticks,
            n_decisions=len(decisions),
            n_fills=len(ledger.fills),
            decisions=decisions,
            equity_curve=equity_curve,
            final_mark=ledger.mark(last_mids),
            fills=[asdict(f) for f in ledger.fills],
        )

    # ---- execution -----------------------------------------------------

    def _execute(self, ledger: Ledger, tick: dict, books: dict[str, dict],
                 final, ts: float) -> Decision:
        action, confidence, rationale = final.action, final.confidence, final.rationale
        if action not in ("buy_yes", "buy_no"):
            return Decision(ts, action, confidence, rationale,
                            executed=False, reason="hold")

        outcomes = list(books.keys())
        target = outcome_for_action(outcomes, action)
        if target is None:
            return Decision(ts, action, confidence, rationale,
                            executed=False, reason="no_matching_outcome")
        opposite = next((o for o in outcomes if o != target), None)
        slug = (tick.get("polymarket") or {}).get("slug", "")

        flip_fill = None
        opp_pos = None
        if opposite is not None:
            opp_pos = next(
                (p for p in ledger.positions.values()
                 if p.market_slug == slug and p.outcome == opposite),
                None,
            )
        if opp_pos is not None:
            bid = books[opposite].get("best_bid")
            if bid is None:
                return Decision(ts, action, confidence, rationale,
                                executed=False, reason="no_bid_to_flip")
            flip = ledger.sell(slug, opposite, opp_pos.shares,
                               [(float(bid), SYNTHETIC_LEVEL_SIZE)], ts=ts)
            flip_fill = asdict(flip)

        ask = books[target].get("best_ask")
        if ask is None:
            return Decision(ts, action, confidence, rationale,
                            executed=False, reason="no_ask", flip_fill=flip_fill)
        if ledger.cash + 1e-9 < self.usdc_per_trade:
            return Decision(ts, action, confidence, rationale,
                            executed=False, reason="insufficient_cash",
                            flip_fill=flip_fill)

        fill = ledger.buy(slug, target, str(books[target].get("token_id", "")),
                          self.usdc_per_trade,
                          [(float(ask), SYNTHETIC_LEVEL_SIZE)], ts=ts)
        return Decision(ts, action, confidence, rationale,
                        executed=True, fill=asdict(fill), flip_fill=flip_fill)
