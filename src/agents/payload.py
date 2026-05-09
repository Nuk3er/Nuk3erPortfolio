"""Build the observation dict that every agent sees.

Pulls the most recent ETH ticks from the JSONL log, fetches a fresh
Polymarket book for the configured market, and runs a short MiroFish
projection. Designed to fail loudly on missing inputs rather than
silently produce a degenerate observation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np

from src.data.eth_spot import fetch_eth_spot
from src.data.polymarket import fetch_market_books, resolve_market
from src.sim.mirofish import (
    DEFAULT_LOG_DIR,
    fit_gbm_params,
    load_eth_series,
    prob_above,
    quantiles,
    simulate_paths,
)


def _recent_eth_summary(log_dir: Path | str, window: int = 60) -> dict[str, Any]:
    ts, mids = load_eth_series(log_dir)
    if mids.size == 0:
        return {"available": False, "reason": "no usable ticks in log"}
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
    log_dir: Path | str,
    horizon_sec: float,
    thresholds: list[float],
    n_paths: int = 5000,
    rng_seed: int | None = 0,
) -> dict[str, Any]:
    ts, mids = load_eth_series(log_dir)
    if mids.size < 30:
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


async def build_observation(
    market_slug: str,
    horizon_sec: float,
    thresholds: list[float],
    log_dir: Path | str = DEFAULT_LOG_DIR,
) -> dict[str, Any]:
    """Assemble one observation snapshot for the swarm.

    Fetches a fresh ETH spot tick + Polymarket book in parallel, summarises
    the recent log series, and runs MiroFish if there are enough ticks.
    """
    import asyncio

    async with httpx.AsyncClient(timeout=10.0) as client:
        market = await resolve_market(client, market_slug)
        eth_now, books = await asyncio.gather(
            fetch_eth_spot(client),
            fetch_market_books(client, market),
            return_exceptions=True,
        )

    obs: dict[str, Any] = {
        "polymarket": {
            "slug": market.slug,
            "question": market.question,
            "outcomes": market.outcomes,
            "books": books if not isinstance(books, BaseException) else {"error": repr(books)},
        },
        "eth_spot_now": eth_now if not isinstance(eth_now, BaseException) else {"error": repr(eth_now)},
        "eth_recent": _recent_eth_summary(log_dir),
        "mirofish": _mirofish_summary(log_dir, horizon_sec, thresholds),
        "thresholds": thresholds,
        "horizon_sec": horizon_sec,
    }
    return obs
