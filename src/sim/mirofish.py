"""MiroFish: tiny GBM Monte Carlo simulator for ETH spot.

Pipeline: read tick JSONL written by `src.main` -> extract ETH mid price
series -> fit drift/vol on log returns -> simulate forward GBM paths ->
report quantiles and threshold-crossing probabilities.

Public API:
    MiroFishEngine  high-level wrapper used elsewhere in the codebase
    load_eth_series, fit_gbm_params, simulate_paths, prob_above, quantiles
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_LOG_DIR = Path(__file__).resolve().parent.parent.parent / "logs"


# ---------- loader ----------------------------------------------------------

def _iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_eth_series(log_dir: Path | str = DEFAULT_LOG_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Load (timestamps, mids) from every ticks-*.jsonl file under log_dir.

    Skips records where eth.mid is missing or non-finite (e.g. error ticks).
    Returns arrays sorted by timestamp.
    """
    log_dir = Path(log_dir)
    ts: list[float] = []
    mids: list[float] = []
    if not log_dir.exists():
        return np.array(ts), np.array(mids)
    for path in sorted(log_dir.glob("ticks-*.jsonl")):
        for record in _iter_jsonl(path):
            eth = record.get("eth")
            if not isinstance(eth, dict):
                continue
            mid = eth.get("mid")
            if mid is None:
                continue
            try:
                mid_f = float(mid)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(mid_f) or mid_f <= 0:
                continue
            ts.append(float(record.get("ts", eth.get("ts", 0.0))))
            mids.append(mid_f)
    arr_ts = np.asarray(ts, dtype=float)
    arr_mid = np.asarray(mids, dtype=float)
    order = np.argsort(arr_ts)
    return arr_ts[order], arr_mid[order]


# ---------- fit -------------------------------------------------------------

@dataclass(frozen=True)
class GBMParams:
    """Continuous-time GBM parameters in per-second units.

    The diffusion model is dS/S = mu_per_sec * dt + sigma_per_sec * dW.
    n_samples is the number of log returns used to fit.
    """
    mu_per_sec: float
    sigma_per_sec: float
    dt_sec: float
    n_samples: int

    def annualized(self) -> dict:
        seconds_per_year = 365.25 * 24 * 3600
        return {
            "mu_annual": self.mu_per_sec * seconds_per_year,
            "sigma_annual": self.sigma_per_sec * math.sqrt(seconds_per_year),
        }


def fit_gbm_params(timestamps: np.ndarray, prices: np.ndarray) -> GBMParams:
    """Fit GBM drift/vol from a price series with possibly irregular spacing.

    Uses only adjacent ticks where dt is within [0.5x, 2x] of the median
    spacing -- this discards gaps caused by restarts / network outages
    that would otherwise inflate the variance estimate.
    """
    if len(prices) < 3:
        raise ValueError(f"need at least 3 ticks to fit GBM, got {len(prices)}")
    timestamps = np.asarray(timestamps, dtype=float)
    prices = np.asarray(prices, dtype=float)

    dt = np.diff(timestamps)
    log_ret = np.diff(np.log(prices))
    if dt.size == 0:
        raise ValueError("need at least 2 distinct timestamps")

    median_dt = float(np.median(dt))
    if median_dt <= 0:
        raise ValueError(f"non-positive median dt: {median_dt}")
    keep = (dt > 0.5 * median_dt) & (dt < 2.0 * median_dt)
    if keep.sum() < 2:
        keep = dt > 0  # fall back to anything strictly positive

    dt = dt[keep]
    log_ret = log_ret[keep]

    # Standardise returns to per-second so a non-uniform sample is handled.
    per_sec_ret = log_ret / dt
    mean_per_sec = float(np.mean(per_sec_ret))
    var_per_sec = float(np.var(log_ret / np.sqrt(dt), ddof=1))

    sigma_per_sec = math.sqrt(max(var_per_sec, 0.0))
    # GBM drift: mu = mean(log return)/dt + sigma^2/2
    mu_per_sec = mean_per_sec + 0.5 * sigma_per_sec**2

    return GBMParams(
        mu_per_sec=mu_per_sec,
        sigma_per_sec=sigma_per_sec,
        dt_sec=median_dt,
        n_samples=int(keep.sum()),
    )


# ---------- simulate --------------------------------------------------------

def simulate_paths(
    s0: float,
    params: GBMParams,
    horizon_sec: float,
    n_paths: int = 10_000,
    n_steps: int = 200,
    rng_seed: int | None = None,
) -> np.ndarray:
    """Simulate n_paths GBM trajectories. Returns array shape (n_paths, n_steps+1).

    Column 0 is s0; column -1 is the terminal price at horizon_sec.
    """
    if s0 <= 0:
        raise ValueError(f"s0 must be positive, got {s0}")
    if horizon_sec <= 0:
        raise ValueError(f"horizon_sec must be positive, got {horizon_sec}")
    if n_paths < 1 or n_steps < 1:
        raise ValueError("n_paths and n_steps must be >= 1")

    rng = np.random.default_rng(rng_seed)
    dt = horizon_sec / n_steps
    drift = (params.mu_per_sec - 0.5 * params.sigma_per_sec**2) * dt
    diffusion = params.sigma_per_sec * math.sqrt(dt)

    z = rng.standard_normal(size=(n_paths, n_steps))
    log_increments = drift + diffusion * z
    log_paths = np.cumsum(log_increments, axis=1)
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = s0
    paths[:, 1:] = s0 * np.exp(log_paths)
    return paths


# ---------- summaries -------------------------------------------------------

def prob_above(paths: np.ndarray, threshold: float, at_index: int = -1) -> float:
    """Fraction of paths whose price at column `at_index` exceeds threshold."""
    return float(np.mean(paths[:, at_index] > threshold))


def quantiles(paths: np.ndarray, qs: Iterable[float], at_index: int = -1) -> dict[float, float]:
    qs = list(qs)
    vals = np.quantile(paths[:, at_index], qs)
    return {float(q): float(v) for q, v in zip(qs, vals)}


# ---------- engine wrapper --------------------------------------------------

@dataclass
class SimulationResult:
    s0: float
    horizon_sec: float
    params: GBMParams
    quantiles: dict[float, float]
    prob_above: dict[float, float]
    n_paths: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["params"] = {**asdict(self.params), **self.params.annualized()}
        return d


class MiroFishEngine:
    """Thin orchestrator over the loader / fitter / simulator."""

    def __init__(self, log_dir: Path | str = DEFAULT_LOG_DIR):
        self.log_dir = Path(log_dir)

    def simulate(
        self,
        horizon_sec: float,
        thresholds: Iterable[float] = (),
        n_paths: int = 10_000,
        n_steps: int = 200,
        rng_seed: int | None = None,
        quantile_levels: Iterable[float] = (0.05, 0.5, 0.95),
    ) -> SimulationResult:
        ts, mids = load_eth_series(self.log_dir)
        if mids.size < 3:
            raise RuntimeError(
                f"not enough ETH ticks in {self.log_dir} to simulate "
                f"({mids.size} usable). Run `python -m src.main` first."
            )
        params = fit_gbm_params(ts, mids)
        s0 = float(mids[-1])
        paths = simulate_paths(s0, params, horizon_sec, n_paths, n_steps, rng_seed)
        return SimulationResult(
            s0=s0,
            horizon_sec=horizon_sec,
            params=params,
            quantiles=quantiles(paths, quantile_levels),
            prob_above={float(t): prob_above(paths, t) for t in thresholds},
            n_paths=n_paths,
        )


# ---------- CLI -------------------------------------------------------------

def cli(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.sim",
                                description="MiroFish ETH GBM simulator")
    p.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    p.add_argument("--horizon", type=float, default=86400.0,
                   help="forecast horizon in seconds (default 1 day)")
    p.add_argument("--threshold", type=float, action="append", default=[],
                   help="ETH price threshold(s) to compute P(S_T > threshold); repeatable")
    p.add_argument("--paths", type=int, default=10_000)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    engine = MiroFishEngine(args.log_dir)
    result = engine.simulate(
        horizon_sec=args.horizon,
        thresholds=args.threshold,
        n_paths=args.paths,
        n_steps=args.steps,
        rng_seed=args.seed,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0
