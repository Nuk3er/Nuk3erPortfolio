"""Phase 6: self-learning layer.

See `src.learn.tracker` for the scoring rule, multiplicative-weights
tracker, weighted tally, and sizing heuristic; `src.learn.records` for the
pending-prediction store the autopilot resolves each round.
"""

from src.learn.records import (
    PredictionRecord,
    load_pending,
    resolve_due,
    save_pending,
)
from src.learn.tracker import (
    DEADBAND,
    RoleStats,
    WeightTracker,
    decision_margin,
    score_action,
    size_trade,
    weighted_tally,
)

__all__ = [
    "DEADBAND",
    "PredictionRecord",
    "RoleStats",
    "WeightTracker",
    "decision_margin",
    "load_pending",
    "resolve_due",
    "save_pending",
    "score_action",
    "size_trade",
    "weighted_tally",
]
