"""Phase 5: historical backtest replay.

See `src.backtest.engine` for the replay loop and `src.backtest.heuristic`
for the offline rule-based swarm baseline.
"""

from src.backtest.engine import (
    BacktestResult,
    Backtester,
    Decision,
    build_observation,
    load_ticks,
    outcome_for_action,
)
from src.backtest.heuristic import HeuristicSwarm

__all__ = [
    "BacktestResult",
    "Backtester",
    "Decision",
    "HeuristicSwarm",
    "build_observation",
    "load_ticks",
    "outcome_for_action",
]
