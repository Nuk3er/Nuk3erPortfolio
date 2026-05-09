import time
from dataclasses import dataclass

import httpx

GAMMA_MARKETS = "https://gamma-api.polymarket.com/markets"
CLOB_BOOK = "https://clob.polymarket.com/book"


@dataclass(frozen=True)
class ResolvedMarket:
    slug: str
    question: str
    outcomes: list[str]          # e.g. ["Yes", "No"]
    token_ids: list[str]         # parallel to outcomes


async def resolve_market(client: httpx.AsyncClient, slug: str) -> ResolvedMarket:
    """Resolve a Polymarket slug to its CLOB token IDs via the Gamma API."""
    resp = await client.get(GAMMA_MARKETS, params={"slug": slug})
    resp.raise_for_status()
    payload = resp.json()
    if not payload:
        raise RuntimeError(f"Polymarket slug not found: {slug!r}")
    market = payload[0] if isinstance(payload, list) else payload

    # Gamma returns these as JSON-encoded strings.
    outcomes = market.get("outcomes")
    token_ids = market.get("clobTokenIds")
    if isinstance(outcomes, str):
        import json
        outcomes = json.loads(outcomes)
    if isinstance(token_ids, str):
        import json
        token_ids = json.loads(token_ids)

    if not outcomes or not token_ids or len(outcomes) != len(token_ids):
        raise RuntimeError(f"Malformed market metadata for slug {slug!r}: {market}")

    return ResolvedMarket(
        slug=slug,
        question=market.get("question", ""),
        outcomes=list(outcomes),
        token_ids=[str(t) for t in token_ids],
    )


async def fetch_book(client: httpx.AsyncClient, token_id: str) -> dict:
    """Fetch the CLOB orderbook for a single outcome token (top-of-book summary)."""
    resp = await client.get(CLOB_BOOK, params={"token_id": token_id})
    resp.raise_for_status()
    book = resp.json()
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    best_bid = float(bids[-1]["price"]) if bids else None
    best_ask = float(asks[0]["price"]) if asks else None
    mid = (best_bid + best_ask) / 2 if best_bid is not None and best_ask is not None else None
    return {
        "token_id": token_id,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "depth": {"bids": len(bids), "asks": len(asks)},
        "ts": time.time(),
    }


async def fetch_full_book(client: httpx.AsyncClient, token_id: str) -> dict:
    """Fetch the CLOB orderbook with the full ladder.

    The Polymarket CLOB returns bids sorted ascending (best bid is last) and
    asks sorted ascending (best ask is first). We normalise here:
      - asks: ascending [(price, size), ...] starting from best ask
      - bids: descending [(price, size), ...] starting from best bid
    Each level is a tuple of floats so the ledger can walk it directly.
    """
    resp = await client.get(CLOB_BOOK, params={"token_id": token_id})
    resp.raise_for_status()
    book = resp.json()
    raw_bids = book.get("bids") or []
    raw_asks = book.get("asks") or []
    bids = [(float(b["price"]), float(b["size"])) for b in raw_bids]
    asks = [(float(a["price"]), float(a["size"])) for a in raw_asks]
    bids.sort(key=lambda x: x[0], reverse=True)  # best bid first
    asks.sort(key=lambda x: x[0])                # best ask first
    best_bid = bids[0][0] if bids else None
    best_ask = asks[0][0] if asks else None
    mid = (best_bid + best_ask) / 2 if best_bid is not None and best_ask is not None else None
    return {
        "token_id": token_id,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "bids": bids,
        "asks": asks,
        "ts": time.time(),
    }


async def fetch_market_books(
    client: httpx.AsyncClient, market: ResolvedMarket
) -> dict:
    """Fetch books for every outcome and bundle them with the market metadata."""
    import asyncio
    books = await asyncio.gather(
        *(fetch_book(client, tid) for tid in market.token_ids),
        return_exceptions=True,
    )
    by_outcome = {}
    for outcome, book in zip(market.outcomes, books):
        by_outcome[outcome] = (
            {"error": repr(book)} if isinstance(book, BaseException) else book
        )
    return {
        "slug": market.slug,
        "question": market.question,
        "books": by_outcome,
    }
