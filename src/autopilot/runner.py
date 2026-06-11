"""Phase 7: autopilot -- one unattended round of the whole pipeline.

A round, in order:
  1. fetch a fresh snapshot (ETH spot + full Polymarket books) and append
     a tick line to the JSONL log so MiroFish keeps learning drift/vol;
  2. resolve any pending prediction records whose horizon passed and feed
     the scores into the WeightTracker (Phase 6);
  3. ask the swarm to vote, with the per-role track record injected into
     the observation so the arbitrator can discount unreliable roles;
  4. turn the final vote into a paper trade: size by confidence x weighted
     tally margin, rotate out of an opposite-side position first;
  5. record a new PredictionRecord, mark-to-market, persist everything.

Designed to be run by cron / GitHub Actions: one invocation = one round,
all state on disk. `run_round` is pure given a Snapshot so tests can drive
it with canned books and a stub swarm; `fetch_snapshot` is the only
networked piece.

Safety rails: paper-only by construction (Phase 4 ledger), a drawdown
circuit breaker that stops opening positions if equity falls below
drawdown_floor x starting cash, a minimum ticket, and a per-trade cap.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.learn.records import (
    PredictionRecord,
    load_pending,
    resolve_due,
    save_pending,
)
from src.learn.tracker import (
    WeightTracker,
    decision_margin,
    size_trade,
    weighted_tally,
)
from src.paper.ledger import Ledger
from src.paper.ledger import load as load_ledger
from src.paper.ledger import save as save_ledger

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STATE_DIR = REPO_ROOT / "state"
DEFAULT_LOG_DIR = REPO_ROOT / "logs"


@dataclass(frozen=True)
class RoundConfig:
    market_slug: str
    thresholds: list[float] = field(default_factory=list)
    horizon_sec: float = 86_400.0     # MiroFish projection horizon
    resolve_sec: float = 3_600.0      # when a round's predictions get scored
    base_frac: float = 0.05
    max_frac: float = 0.10
    min_ticket: float = 5.0
    drawdown_floor: float = 0.5
    state_dir: Path = DEFAULT_STATE_DIR
    log_dir: Path = DEFAULT_LOG_DIR


@dataclass
class Snapshot:
    """Everything one round needs from the outside world."""

    ts: float
    slug: str
    question: str
    outcomes: list[str]               # [YES-ish, NO-ish] for binary markets
    token_ids: list[str]              # parallel to outcomes
    books: dict[str, dict]            # outcome -> {bids, asks, mid, best_bid, best_ask}
    eth_spot: dict | None
    observation: dict[str, Any]


# ---------- snapshot (network) ------------------------------------------------

def _book_summary(book: dict) -> dict:
    return {
        "token_id": book.get("token_id"),
        "best_bid": book.get("best_bid"),
        "best_ask": book.get("best_ask"),
        "mid": book.get("mid"),
        "depth": {"bids": len(book.get("bids") or []), "asks": len(book.get("asks") or [])},
    }


def _append_tick(log_dir: Path, record: dict) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with (log_dir / f"ticks-{day}.jsonl").open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")


async def fetch_snapshot(cfg: RoundConfig) -> Snapshot:
    """Fetch market + spot, log a tick, and assemble the swarm observation."""
    import asyncio

    import httpx

    from src.agents.payload import _mirofish_summary, _recent_eth_summary
    from src.data.eth_spot import fetch_eth_spot
    from src.data.polymarket import fetch_full_book, resolve_market

    async with httpx.AsyncClient(timeout=10.0) as client:
        market = await resolve_market(client, cfg.market_slug)
        results = await asyncio.gather(
            fetch_eth_spot(client),
            *(fetch_full_book(client, tid) for tid in market.token_ids),
            return_exceptions=True,
        )

    eth = results[0] if not isinstance(results[0], BaseException) else None
    books: dict[str, dict] = {}
    for outcome, token_id, book in zip(market.outcomes, market.token_ids, results[1:]):
        if isinstance(book, BaseException):
            books[outcome] = {"token_id": token_id, "error": repr(book),
                              "bids": [], "asks": [], "mid": None,
                              "best_bid": None, "best_ask": None}
        else:
            books[outcome] = book

    ts = time.time()
    summaries = {o: _book_summary(b) for o, b in books.items()}
    _append_tick(cfg.log_dir, {
        "ts": ts,
        "eth": eth if eth is not None else {"error": repr(results[0])},
        "polymarket": {"slug": market.slug, "question": market.question, "books": summaries},
        "source": "autopilot",
    })

    thresholds = list(cfg.thresholds)
    if not thresholds and eth and eth.get("mid"):
        thresholds = [round(float(eth["mid"]))]   # default strike: P(above spot)

    observation = {
        "polymarket": {
            "slug": market.slug,
            "question": market.question,
            "outcomes": market.outcomes,
            "books": summaries,
        },
        "eth_spot_now": eth if eth is not None else {"error": repr(results[0])},
        "eth_recent": _recent_eth_summary(cfg.log_dir),
        "mirofish": _mirofish_summary(cfg.log_dir, cfg.horizon_sec, thresholds),
        "thresholds": thresholds,
        "horizon_sec": cfg.horizon_sec,
    }
    return Snapshot(
        ts=ts, slug=market.slug, question=market.question,
        outcomes=list(market.outcomes), token_ids=list(market.token_ids),
        books=books, eth_spot=eth, observation=observation,
    )


# ---------- one round (pure given a Snapshot) -----------------------------------

def _mids(snapshot: Snapshot) -> dict[tuple[str, str], float]:
    return {
        (snapshot.slug, outcome): book["mid"]
        for outcome, book in snapshot.books.items()
        if book.get("mid") is not None
    }


def _fill_dict(fill) -> dict:
    from dataclasses import asdict
    return asdict(fill)


def run_round(
    snapshot: Snapshot,
    ledger: Ledger,
    tracker: WeightTracker,
    pending: list[PredictionRecord],
    swarm,
    cfg: RoundConfig,
) -> tuple[dict, list[dict], list[PredictionRecord]]:
    """Run one round. Mutates ledger and tracker.

    swarm is anything with .vote(observation) -> SwarmResult, or None to
    skip voting (bookkeeping still runs). Returns (summary, score_events,
    pending_after).
    """
    now = snapshot.ts
    binary = len(snapshot.outcomes) == 2
    yes_outcome = snapshot.outcomes[0] if binary else None
    no_outcome = snapshot.outcomes[1] if binary else None
    yes_mid = snapshot.books.get(yes_outcome, {}).get("mid") if binary else None

    # 1. Resolve due predictions and learn from them.
    pending, events, dropped = resolve_due(pending, now, yes_mid)
    for event in events:
        tracker.update(event["role"], event["score"])

    # 2. Decide.
    action, reason = "hold", None
    result = None
    tally: dict[str, float] | None = None
    margin: float | None = None
    trade = rotation = None

    mark_before = ledger.mark(_mids(snapshot))
    if not binary:
        reason = "not_binary"
    elif mark_before["equity"] < cfg.drawdown_floor * ledger.starting_cash:
        reason = "circuit_breaker"
    elif swarm is None:
        reason = "no_llm"
    elif yes_mid is None:
        reason = "no_book"
    else:
        observation = dict(snapshot.observation)
        observation["swarm_track_record"] = tracker.track_record()
        try:
            result = swarm.vote(observation)
        except Exception as exc:  # noqa: BLE001 -- a flaky LLM must not kill the round
            reason = f"swarm_error: {exc!r}"
        if result is not None:
            action = result.final.action
            tally = weighted_tally(result.votes, tracker.weights())
            margin = decision_margin(tally, action)
            if action in ("buy_yes", "buy_no"):
                trade, rotation, veto = _execute(
                    snapshot, ledger, action, result.final.confidence, margin, cfg,
                    yes_outcome, no_outcome,
                )
                if veto:
                    reason = veto

    # 3. Record the new prediction for future scoring.
    if result is not None and yes_mid is not None:
        pending.append(PredictionRecord(
            ts=now,
            resolve_after_sec=cfg.resolve_sec,
            yes_outcome=yes_outcome,
            yes_mid=yes_mid,
            eth_mid=(snapshot.eth_spot or {}).get("mid"),
            votes=[{"role": v.role, "action": v.action, "confidence": v.confidence}
                   for v in result.votes],
            final={"role": result.final.role, "action": result.final.action,
                   "confidence": result.final.confidence},
        ))

    mark = ledger.mark(_mids(snapshot))
    summary = {
        "ts": now,
        "slug": snapshot.slug,
        "action": action,
        "reason": reason,
        "tally": tally,
        "margin": margin,
        "trade": trade,
        "rotation": rotation,
        "resolved": len(events),
        "dropped_stale": len(dropped),
        "pending": len(pending),
        "votes": [v.to_dict() for v in result.votes] if result else None,
        "final": result.final.to_dict() if result else None,
        "weights": {role: round(w, 4) for role, w in sorted(tracker.weights().items())},
        "mark": {
            "cash": mark["cash"],
            "equity": mark["equity"],
            "total_pnl": mark["total_pnl"],
            "n_positions": len(mark["positions"]),
        },
    }
    return summary, events, pending


def _execute(
    snapshot: Snapshot,
    ledger: Ledger,
    action: str,
    confidence: float,
    margin: float,
    cfg: RoundConfig,
    yes_outcome: str,
    no_outcome: str,
) -> tuple[dict | None, dict | None, str | None]:
    """Rotate out of the opposite side if held, then buy the chosen side.

    Returns (trade, rotation, veto_reason). Never holds both sides at once:
    if the opposite position can't be sold (no bids), the buy is skipped.
    """
    target = yes_outcome if action == "buy_yes" else no_outcome
    opposite = no_outcome if action == "buy_yes" else yes_outcome

    rotation = None
    opp_pos = ledger.positions.get(f"{snapshot.slug}::{opposite}")
    if opp_pos is not None and opp_pos.shares > 0:
        opp_bids = snapshot.books.get(opposite, {}).get("bids") or []
        if not opp_bids:
            return None, None, "rotation_blocked"
        fill = ledger.sell(snapshot.slug, opposite, opp_pos.shares, opp_bids, ts=snapshot.ts)
        rotation = _fill_dict(fill)

    book = snapshot.books.get(target, {})
    asks = book.get("asks") or []
    if not asks:
        return None, rotation, "no_depth"

    usdc = size_trade(
        ledger.cash, confidence, margin,
        base_frac=cfg.base_frac, max_frac=cfg.max_frac, min_ticket=cfg.min_ticket,
    )
    if usdc <= 0:
        return None, rotation, "ticket_below_min"

    token_id = snapshot.token_ids[snapshot.outcomes.index(target)]
    fill = ledger.buy(snapshot.slug, target, token_id, usdc, asks, ts=snapshot.ts)
    return _fill_dict(fill), rotation, None


# ---------- persistence wrapper --------------------------------------------------

def _paths(state_dir: Path) -> dict[str, Path]:
    return {
        "ledger": state_dir / "paper.json",
        "trades": state_dir / "trades.jsonl",
        "weights": state_dir / "weights.json",
        "pending": state_dir / "pending.json",
        "scores": state_dir / "scores.jsonl",
        "rounds": state_dir / "rounds.jsonl",
    }


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, default=str) + "\n")


def load_tracker(state_dir: Path) -> WeightTracker:
    path = _paths(state_dir)["weights"]
    if not path.exists():
        return WeightTracker()
    return WeightTracker.from_dict(json.loads(path.read_text()))


def execute_round(cfg: RoundConfig, snapshot: Snapshot, swarm) -> dict:
    """Load state, run one round, persist state. Returns the round summary."""
    paths = _paths(cfg.state_dir)
    ledger = load_ledger(paths["ledger"])
    tracker = load_tracker(cfg.state_dir)
    pending = load_pending(paths["pending"])

    summary, events, pending = run_round(snapshot, ledger, tracker, pending, swarm, cfg)

    save_ledger(ledger, paths["ledger"], paths["trades"])
    paths["weights"].parent.mkdir(parents=True, exist_ok=True)
    paths["weights"].write_text(json.dumps(tracker.to_dict(), indent=2))
    save_pending(paths["pending"], pending)
    for event in events:
        _append_jsonl(paths["scores"], event)
    _append_jsonl(paths["rounds"], summary)
    return summary
