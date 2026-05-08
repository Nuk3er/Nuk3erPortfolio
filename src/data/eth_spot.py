import time

import httpx

BINANCE_BOOK_TICKER = "https://api.binance.com/api/v3/ticker/bookTicker"
COINBASE_TICKER = "https://api.exchange.coinbase.com/products/ETH-USD/ticker"


async def _fetch_binance(client: httpx.AsyncClient) -> dict:
    resp = await client.get(BINANCE_BOOK_TICKER, params={"symbol": "ETHUSDT"})
    resp.raise_for_status()
    data = resp.json()
    bid = float(data["bidPrice"])
    ask = float(data["askPrice"])
    return {
        "source": "binance",
        "symbol": "ETHUSDT",
        "bid": bid,
        "ask": ask,
        "mid": (bid + ask) / 2,
        "ts": time.time(),
    }


async def _fetch_coinbase(client: httpx.AsyncClient) -> dict:
    resp = await client.get(COINBASE_TICKER)
    resp.raise_for_status()
    data = resp.json()
    bid = float(data["bid"])
    ask = float(data["ask"])
    return {
        "source": "coinbase",
        "symbol": "ETH-USD",
        "bid": bid,
        "ask": ask,
        "mid": (bid + ask) / 2,
        "ts": time.time(),
    }


async def fetch_eth_spot(client: httpx.AsyncClient) -> dict:
    """Return the current ETH top-of-book.

    Tries Binance first; falls back to Coinbase if Binance is unreachable
    (e.g. region-blocked with HTTP 451). Shape: {source, symbol, bid, ask,
    mid, ts}. Raises the underlying httpx error only if both feeds fail.
    """
    try:
        return await _fetch_binance(client)
    except httpx.HTTPError:
        return await _fetch_coinbase(client)
