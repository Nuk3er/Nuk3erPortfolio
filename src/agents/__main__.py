"""CLI: run one round of swarm voting.

Usage:
    python -m src.agents --threshold 3500 --threshold 4000

Reads POLYMARKET_MARKET_SLUG and GEMINI_API_KEY from .env. Fetches the
current Polymarket book + a fresh ETH tick, runs MiroFish on the existing
log, sends one round of six Gemini calls, prints the result as JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from src.agents.payload import build_observation
from src.agents.swarm import AgentSwarm, GoogleGeminiClient
from src.config import load


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m src.agents",
                                description="Run one round of the six-agent Gemini swarm.")
    p.add_argument("--threshold", type=float, action="append", default=[],
                   help="ETH strike(s) the market resolves on; repeatable")
    p.add_argument("--horizon", type=float, default=86400.0,
                   help="MiroFish horizon in seconds (default 1 day)")
    p.add_argument("--model", default=None,
                   help="Override Gemini model (default gemini-2.5-flash, free tier)")
    return p.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    cfg = load()
    obs = await build_observation(
        market_slug=cfg.polymarket_market_slug,
        horizon_sec=args.horizon,
        thresholds=args.threshold,
    )
    client_kwargs = {}
    if args.model:
        client_kwargs["model"] = args.model
    client = GoogleGeminiClient(**client_kwargs)
    swarm = AgentSwarm(client)
    result = swarm.vote(obs)
    print(json.dumps(result.to_dict(), indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
