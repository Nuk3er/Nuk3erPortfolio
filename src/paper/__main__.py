"""Paper-trading CLI.

Subcommands:
  status                              show cash, positions, fills count
  buy --outcome X --usdc N            paper market buy at current best ask
  sell --outcome X --shares N         paper market sell at current best bid
  mark                                fetch books, print MTM and total P&L
  settle --winner X                   resolve a market; pay $1/share to winners
  reset --yes                         wipe state file

State lives in ./state/paper.json; trade log appends to ./state/trades.jsonl.
Both are gitignored.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

import httpx

from src.config import load as load_config
from src.data.polymarket import fetch_full_book, resolve_market
from src.paper.ledger import Ledger, load, save

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STATE_PATH = REPO_ROOT / "state" / "paper.json"
TRADES_PATH = REPO_ROOT / "state" / "trades.jsonl"


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


async def _fetch_books(slug: str) -> dict:
    async with httpx.AsyncClient(timeout=10.0) as client:
        market = await resolve_market(client, slug)
        books = await asyncio.gather(
            *(fetch_full_book(client, tid) for tid in market.token_ids)
        )
    return {
        "market": market,
        "books_by_outcome": dict(zip(market.outcomes, books)),
    }


def _outcome_to_book(snapshot: dict, outcome: str) -> tuple[str, dict]:
    market = snapshot["market"]
    if outcome not in market.outcomes:
        raise SystemExit(
            f"unknown outcome {outcome!r}; market has {market.outcomes}"
        )
    token_id = market.token_ids[market.outcomes.index(outcome)]
    return token_id, snapshot["books_by_outcome"][outcome]


def cmd_status(_args) -> int:
    ledger = load(STATE_PATH)
    _print({
        "cash": ledger.cash,
        "starting_cash": ledger.starting_cash,
        "realized_pnl": ledger.realized_pnl,
        "fee_bps": ledger.fee_bps,
        "positions": {k: asdict(v) for k, v in ledger.positions.items()},
        "state_path": str(STATE_PATH),
    })
    return 0


def cmd_buy(args) -> int:
    cfg = load_config()
    slug = cfg.polymarket_market_slug
    snapshot = asyncio.run(_fetch_books(slug))
    token_id, book = _outcome_to_book(snapshot, args.outcome)
    ledger = load(STATE_PATH)
    fill = ledger.buy(slug, args.outcome, token_id, args.usdc, book["asks"])
    save(ledger, STATE_PATH, TRADES_PATH)
    _print({"fill": asdict(fill), "cash_after": ledger.cash})
    return 0


def cmd_sell(args) -> int:
    cfg = load_config()
    slug = cfg.polymarket_market_slug
    snapshot = asyncio.run(_fetch_books(slug))
    _, book = _outcome_to_book(snapshot, args.outcome)
    ledger = load(STATE_PATH)
    fill = ledger.sell(slug, args.outcome, args.shares, book["bids"])
    save(ledger, STATE_PATH, TRADES_PATH)
    _print({"fill": asdict(fill), "cash_after": ledger.cash})
    return 0


def cmd_mark(_args) -> int:
    cfg = load_config()
    slug = cfg.polymarket_market_slug
    snapshot = asyncio.run(_fetch_books(slug))
    ledger = load(STATE_PATH)
    mids = {}
    for outcome, book in snapshot["books_by_outcome"].items():
        if book["mid"] is not None:
            mids[(slug, outcome)] = book["mid"]
    _print(ledger.mark(mids))
    return 0


def cmd_settle(args) -> int:
    cfg = load_config()
    slug = cfg.polymarket_market_slug
    ledger = load(STATE_PATH)
    summary = ledger.settle(slug, args.winner)
    save(ledger, STATE_PATH, TRADES_PATH)
    _print({"settled": summary, "cash_after": ledger.cash,
            "realized_pnl_after": ledger.realized_pnl})
    return 0


def cmd_reset(args) -> int:
    if not args.yes:
        print("refusing to wipe state without --yes", file=sys.stderr)
        return 1
    if STATE_PATH.exists():
        STATE_PATH.unlink()
    if TRADES_PATH.exists() and args.also_trades:
        TRADES_PATH.unlink()
    print("state cleared")
    return 0


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m src.paper")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="show ledger snapshot")
    sub.add_parser("mark", help="fetch books and print MTM")

    pb = sub.add_parser("buy", help="paper market buy")
    pb.add_argument("--outcome", required=True)
    pb.add_argument("--usdc", required=True, type=float)

    ps = sub.add_parser("sell", help="paper market sell")
    ps.add_argument("--outcome", required=True)
    ps.add_argument("--shares", required=True, type=float)

    pst = sub.add_parser("settle", help="resolve current market")
    pst.add_argument("--winner", required=True)

    pr = sub.add_parser("reset", help="wipe state")
    pr.add_argument("--yes", action="store_true")
    pr.add_argument("--also-trades", action="store_true",
                    help="also delete trades.jsonl")

    return p.parse_args(argv)


HANDLERS = {
    "status": cmd_status,
    "buy": cmd_buy,
    "sell": cmd_sell,
    "mark": cmd_mark,
    "settle": cmd_settle,
    "reset": cmd_reset,
}


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    return HANDLERS[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
