"""Phase 7: autopilot -- unattended rounds for cron / GitHub Actions.

See `src.autopilot.runner` for the round pipeline and
`python -m src.autopilot --help` for the CLI.
"""

from src.autopilot.runner import (
    RoundConfig,
    Snapshot,
    execute_round,
    fetch_snapshot,
    load_tracker,
    run_round,
)

__all__ = [
    "RoundConfig",
    "Snapshot",
    "execute_round",
    "fetch_snapshot",
    "load_tracker",
    "run_round",
]
