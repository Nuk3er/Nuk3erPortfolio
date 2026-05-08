import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from src.config import load
from src.data.eth_spot import fetch_eth_spot
from src.data.polymarket import fetch_market_books, resolve_market

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


def _log_path() -> Path:
    LOG_DIR.mkdir(exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return LOG_DIR / f"ticks-{today}.jsonl"


def _serialize(value):
    if isinstance(value, BaseException):
        return {"error": repr(value)}
    return value


async def run() -> None:
    cfg = load()
    async with httpx.AsyncClient(timeout=10.0) as client:
        market = await resolve_market(client, cfg.polymarket_market_slug)
        print(
            json.dumps(
                {
                    "event": "market_resolved",
                    "slug": market.slug,
                    "question": market.question,
                    "outcomes": market.outcomes,
                }
            ),
            flush=True,
        )

        while True:
            tick_started = time.time()
            eth, pm = await asyncio.gather(
                fetch_eth_spot(client),
                fetch_market_books(client, market),
                return_exceptions=True,
            )
            record = {
                "ts": tick_started,
                "eth": _serialize(eth),
                "polymarket": _serialize(pm),
            }
            line = json.dumps(record)
            print(line, flush=True)
            with _log_path().open("a") as f:
                f.write(line + "\n")

            elapsed = time.time() - tick_started
            await asyncio.sleep(max(0.0, cfg.tick_seconds - elapsed))


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("interrupted, exiting", file=sys.stderr)


if __name__ == "__main__":
    main()
