import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.sim.mirofish import (
    GBMParams,
    MiroFishEngine,
    fit_gbm_params,
    load_eth_series,
    prob_above,
    quantiles,
    simulate_paths,
)


def _synthetic_gbm(s0=3000.0, mu=2e-7, sigma=8e-5, dt=5.0, n=4000, seed=42):
    """Generate a tick series from known GBM parameters."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n - 1)
    log_inc = (mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z
    log_path = np.concatenate([[math.log(s0)], math.log(s0) + np.cumsum(log_inc)])
    prices = np.exp(log_path)
    timestamps = np.arange(n, dtype=float) * dt
    return timestamps, prices


def test_fit_round_trips_known_gbm():
    mu, sigma = 2e-7, 8e-5
    ts, prices = _synthetic_gbm(mu=mu, sigma=sigma, n=4000)
    fit = fit_gbm_params(ts, prices)
    # sigma should recover within ~10%, mu is much noisier (small sample drift).
    assert fit.sigma_per_sec == pytest.approx(sigma, rel=0.1)
    assert fit.dt_sec == pytest.approx(5.0)
    assert fit.n_samples > 3000


def test_simulate_paths_shape_and_terminal_stats():
    params = GBMParams(mu_per_sec=0.0, sigma_per_sec=1e-4, dt_sec=5.0, n_samples=1000)
    paths = simulate_paths(s0=100.0, params=params, horizon_sec=3600,
                           n_paths=20_000, n_steps=100, rng_seed=7)
    assert paths.shape == (20_000, 101)
    assert np.all(paths[:, 0] == 100.0)
    # Analytical: E[ln S_T - ln S_0] = (mu - sigma^2/2)*T = -0.5*sigma^2*T
    expected_mean_logret = -0.5 * params.sigma_per_sec**2 * 3600
    actual_mean_logret = float(np.mean(np.log(paths[:, -1] / 100.0)))
    assert actual_mean_logret == pytest.approx(expected_mean_logret, abs=5e-4)
    expected_var = params.sigma_per_sec**2 * 3600
    actual_var = float(np.var(np.log(paths[:, -1] / 100.0)))
    assert actual_var == pytest.approx(expected_var, rel=0.05)


def test_prob_above_and_quantiles_consistency():
    params = GBMParams(mu_per_sec=0.0, sigma_per_sec=1e-4, dt_sec=5.0, n_samples=1000)
    paths = simulate_paths(s0=100.0, params=params, horizon_sec=3600,
                           n_paths=10_000, n_steps=50, rng_seed=11)
    median = quantiles(paths, [0.5])[0.5]
    # Half the paths should be above the median by construction.
    assert prob_above(paths, median) == pytest.approx(0.5, abs=0.01)
    p_low = prob_above(paths, 50.0)
    p_high = prob_above(paths, 1000.0)
    assert p_low > p_high
    assert 0.0 <= p_high < p_low <= 1.0


def test_load_eth_series_filters_bad_records(tmp_path: Path):
    log = tmp_path / "ticks-2026-05-09.jsonl"
    log.write_text(
        "\n".join([
            json.dumps({"ts": 1.0, "eth": {"mid": 3000.0}}),
            json.dumps({"ts": 2.0, "eth": {"mid": None}}),
            json.dumps({"ts": 3.0, "eth": {"error": "boom"}}),
            json.dumps({"ts": 4.0, "eth": {"mid": "not a number"}}),
            json.dumps({"ts": 5.0, "eth": {"mid": -1.0}}),
            json.dumps({"ts": 6.0, "eth": {"mid": 3001.5}}),
            "not json at all",
        ])
        + "\n"
    )
    ts, mids = load_eth_series(tmp_path)
    assert ts.tolist() == [1.0, 6.0]
    assert mids.tolist() == [3000.0, 3001.5]


def test_engine_end_to_end(tmp_path: Path):
    ts, prices = _synthetic_gbm(s0=3000.0, n=2000, seed=3)
    log = tmp_path / "ticks-2026-05-09.jsonl"
    with log.open("w") as f:
        for t, p in zip(ts, prices):
            f.write(json.dumps({"ts": float(t), "eth": {"mid": float(p)}}) + "\n")
    engine = MiroFishEngine(tmp_path)
    result = engine.simulate(
        horizon_sec=600.0,
        thresholds=[3000.0],
        n_paths=2000,
        n_steps=50,
        rng_seed=99,
    )
    assert result.s0 > 0
    assert result.n_paths == 2000
    assert 0.0 <= result.prob_above[3000.0] <= 1.0
    assert 0.05 in result.quantiles and 0.95 in result.quantiles
    assert result.quantiles[0.05] < result.quantiles[0.95]


def test_engine_errors_on_empty_logs(tmp_path: Path):
    engine = MiroFishEngine(tmp_path)
    with pytest.raises(RuntimeError, match="not enough ETH ticks"):
        engine.simulate(horizon_sec=60.0)
