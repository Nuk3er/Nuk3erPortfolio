"""Autopilot CLI.

Subcommands:
  round                 run exactly one round (cron / GitHub Actions entrypoint)
  loop --every N        run a round every N seconds (VPS / always-on box)
  status                print weights, pending predictions, ledger snapshot

`round` and `loop` need POLYMARKET_MARKET_SLUG (env or .env). Without
GEMINI_API_KEY (or with --no-llm) the round still logs a tick, resolves
pending predictions, and marks-to-market -- it just doesn't open trades.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from src.autopilot.runner import (
    DEFAULT_STATE_DIR,
    RoundConfig,
    _paths,
    execute_round,
    fetch_snapshot,
    load_tracker,
)
from src.config import load as load_config


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_thresholds() -> list[float]:
    raw = os.environ.get("AUTOPILOT_THRESHOLDS", "").strip()
    return [float(t) for t in raw.split(",") if t.strip()] if raw else []


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m src.autopilot")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_round_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--threshold", type=float, action="append", default=None,
                        help="ETH strike(s) for MiroFish; repeatable. "
                             "Defaults to AUTOPILOT_THRESHOLDS or current spot.")
        sp.add_argument("--horizon", type=float, default=86_400.0,
                        help="MiroFish projection horizon in seconds (default 1 day)")
        sp.add_argument("--resolve-sec", type=float,
                        default=_env_float("AUTOPILOT_RESOLVE_SEC", 3_600.0),
                        help="seconds before a round's predictions are scored "
                             "(default 3600 or AUTOPILOT_RESOLVE_SEC)")
        sp.add_argument("--model", default=None,
                        help="override Gemini model (default gemini-2.5-flash)")
        sp.add_argument("--no-llm", action="store_true",
                        help="skip the swarm: tick + resolution + MTM only")
        sp.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)

    pr = sub.add_parser("round", help="run one autopilot round")
    add_round_args(pr)

    pl = sub.add_parser("loop", help="run rounds forever (for a VPS, not Actions)")
    add_round_args(pl)
    pl.add_argument("--every", type=float, default=_env_float("AUTOPILOT_EVERY", 3_600.0),
                    help="seconds between rounds (default 3600 or AUTOPILOT_EVERY)")

    ps = sub.add_parser("status", help="print weights + pending + ledger")
    ps.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)

    return p.parse_args(argv)


def _build_cfg(args: argparse.Namespace) -> RoundConfig:
    cfg = load_config()
    thresholds = args.threshold if args.threshold is not None else _env_thresholds()
    return RoundConfig(
        market_slug=cfg.polymarket_market_slug,
        thresholds=thresholds,
        horizon_sec=args.horizon,
        resolve_sec=args.resolve_sec,
        state_dir=args.state_dir,
    )


def _build_swarm(args: argparse.Namespace):
    if args.no_llm:
        return None
    if not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY not set -- running without the swarm (no trades)",
              file=sys.stderr)
        return None
    from src.agents.swarm import AgentSwarm, GoogleGeminiClient
    kwargs = {"model": args.model} if args.model else {}
    return AgentSwarm(GoogleGeminiClient(**kwargs))


def cmd_round(args: argparse.Namespace) -> int:
    cfg = _build_cfg(args)
    snapshot = asyncio.run(fetch_snapshot(cfg))
    summary = execute_round(cfg, snapshot, _build_swarm(args))
    print(json.dumps(summary, indent=2, default=str))
    return 0


def cmd_loop(args: argparse.Namespace) -> int:
    cfg = _build_cfg(args)
    swarm = _build_swarm(args)
    while True:
        started = time.time()
        try:
            snapshot = asyncio.run(fetch_snapshot(cfg))
            summary = execute_round(cfg, snapshot, swarm)
            print(json.dumps(summary, default=str), flush=True)
        except Exception as exc:  # noqa: BLE001 -- one bad round must not kill the loop
            print(f"round failed: {exc!r}", file=sys.stderr, flush=True)
        time.sleep(max(0.0, args.every - (time.time() - started)))


def cmd_status(args: argparse.Namespace) -> int:
    paths = _paths(args.state_dir)
    tracker = load_tracker(args.state_dir)
    ledger_raw = (json.loads(paths["ledger"].read_text())
                  if paths["ledger"].exists() else None)
    last_rounds = []
    if paths["rounds"].exists():
        lines = paths["rounds"].read_text().splitlines()
        last_rounds = [json.loads(line) for line in lines[-3:]]
    from src.learn.records import load_pending
    print(json.dumps({
        "track_record": tracker.track_record(),
        "pending_predictions": len(load_pending(paths["pending"])),
        "ledger": ledger_raw,
        "last_rounds": last_rounds,
        "state_dir": str(args.state_dir),
    }, indent=2, default=str))
    return 0


HANDLERS = {"round": cmd_round, "loop": cmd_loop, "status": cmd_status}


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    try:
        return HANDLERS[args.cmd](args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
