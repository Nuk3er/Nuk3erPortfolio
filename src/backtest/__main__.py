"""CLI: replay logged ticks through a swarm and print the backtest result.

Usage:
    python -m src.backtest --every 300 --usdc 25 --threshold 3500

Offline by default: decisions come from the deterministic HeuristicSwarm,
so no API key is needed and runs are reproducible. Pass --gemini to replay
through the real six-agent swarm instead -- each decision then costs six
Gemini calls, so mind the free-tier rate limit (--round-sleep 36 keeps a
replay under 10 RPM).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from src.backtest.engine import Backtester, load_ticks
from src.backtest.heuristic import HeuristicSwarm
from src.sim.mirofish import DEFAULT_LOG_DIR


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.backtest",
        description="Replay logged ticks through the swarm against a paper ledger.",
    )
    p.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    p.add_argument("--every", type=float, default=300.0,
                   help="seconds between swarm decisions (default 300)")
    p.add_argument("--usdc", type=float, default=25.0,
                   help="stake per executed trade (default 25)")
    p.add_argument("--cash", type=float, default=1_000.0,
                   help="starting paper cash (default 1000)")
    p.add_argument("--fee-bps", type=float, default=0.0)
    p.add_argument("--horizon", type=float, default=86_400.0,
                   help="MiroFish horizon in seconds (default 1 day)")
    p.add_argument("--threshold", type=float, action="append", default=[],
                   help="ETH strike(s) the market resolves on; repeatable")
    p.add_argument("--paths", type=int, default=2_000,
                   help="MiroFish paths per decision (default 2000)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gemini", action="store_true",
                   help="use the real Gemini swarm instead of the offline heuristic")
    p.add_argument("--model", default=None,
                   help="Gemini model override (implies --gemini)")
    p.add_argument("--round-sleep", type=float, default=0.0,
                   help="seconds to sleep after each Gemini round (free tier: ~36)")
    return p.parse_args(argv)


def _make_vote_fn(args: argparse.Namespace):
    if not (args.gemini or args.model):
        return HeuristicSwarm().vote

    from dotenv import load_dotenv

    load_dotenv()
    from src.agents.swarm import AgentSwarm, GoogleGeminiClient

    client = GoogleGeminiClient(**({"model": args.model} if args.model else {}))
    swarm = AgentSwarm(client)
    if args.round_sleep <= 0:
        return swarm.vote

    def vote(obs):
        result = swarm.vote(obs)
        time.sleep(args.round_sleep)
        return result

    return vote


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    ticks = load_ticks(args.log_dir)
    if not ticks:
        print(f"no ticks found under {args.log_dir}; run `python -m src.main` first",
              file=sys.stderr)
        return 1
    backtester = Backtester(
        _make_vote_fn(args),
        decide_every_sec=args.every,
        usdc_per_trade=args.usdc,
        starting_cash=args.cash,
        fee_bps=args.fee_bps,
        horizon_sec=args.horizon,
        thresholds=args.threshold,
        mirofish_paths=args.paths,
        rng_seed=args.seed,
    )
    try:
        result = backtester.replay(ticks)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    print(json.dumps(result.to_dict(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
