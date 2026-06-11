"""Phase 6: self-learning layer -- per-role track record and adaptive weights.

Every autopilot round, the five role agents vote. Once the round's
resolution horizon passes, each vote is scored against what the YES mid
actually did (rose, fell, or stayed inside a deadband). Scores drive a
multiplicative-weights update, so persistently-right roles gain influence
and persistently-wrong ones lose it.

The learned weights feed back into the bot in two places:
  * deterministic position sizing -- the weighted tally margin scales the
    ticket (see :func:`weighted_tally` / :func:`size_trade`);
  * the arbitrator's prompt -- it sees each role's weight and hit-rate via
    the ``swarm_track_record`` section of the observation.

Honesty note: the learning signal is the *direction of the YES mid* over a
short horizon. That is noisy and regime-dependent; treat the weights as an
adaptive prior, not as evidence of edge. No network calls here -- pure,
unit-testable bookkeeping.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

# A yes-mid move smaller than this (in price units, i.e. 0.005 = half a cent
# of probability) counts as "flat".
DEADBAND = 0.005

# Multiplicative-weights learning rate and EWMA smoothing for the hit-rate.
ETA = 0.35
ALPHA = 0.2

# Weights are clamped so no role is ever silenced or runs away.
W_MIN = 0.25
W_MAX = 4.0

# Payoffs for a "hold" vote: mild reward for correctly predicting chop,
# mild penalty for holding through a real move.
HOLD_RIGHT = 0.5
HOLD_WRONG = -0.25


# ---------- scoring ----------------------------------------------------------

def score_action(
    action: str,
    confidence: float,
    delta_yes_mid: float,
    deadband: float = DEADBAND,
) -> float:
    """Score one vote in [-1, 1] given the realized YES-mid move.

    buy_yes pays +1 if the YES mid rose past the deadband, -1 if it fell
    past it, 0 inside it; buy_no is the mirror image. hold pays HOLD_RIGHT
    inside the deadband and HOLD_WRONG outside it. The directional payoff
    is then scaled by the agent's stated confidence.
    """
    if action == "buy_yes":
        payoff = 1.0 if delta_yes_mid > deadband else (-1.0 if delta_yes_mid < -deadband else 0.0)
    elif action == "buy_no":
        payoff = 1.0 if delta_yes_mid < -deadband else (-1.0 if delta_yes_mid > deadband else 0.0)
    elif action == "hold":
        payoff = HOLD_RIGHT if abs(delta_yes_mid) <= deadband else HOLD_WRONG
    else:
        raise ValueError(f"unknown action {action!r}")
    confidence = max(0.0, min(1.0, float(confidence)))
    return payoff * confidence


# ---------- per-role stats ----------------------------------------------------

@dataclass
class RoleStats:
    weight: float = 1.0
    n_scored: int = 0
    ewma_hit: float = 0.5  # 0.5 = coin-flip prior
    last_score: float = 0.0


class WeightTracker:
    """Mutable per-role track record. Persist via to_dict/from_dict."""

    def __init__(
        self,
        stats: dict[str, RoleStats] | None = None,
        eta: float = ETA,
        alpha: float = ALPHA,
        w_min: float = W_MIN,
        w_max: float = W_MAX,
    ):
        self.stats: dict[str, RoleStats] = stats if stats is not None else {}
        self.eta = eta
        self.alpha = alpha
        self.w_min = w_min
        self.w_max = w_max

    def _get(self, role: str) -> RoleStats:
        if role not in self.stats:
            self.stats[role] = RoleStats()
        return self.stats[role]

    def weight(self, role: str) -> float:
        return self.stats[role].weight if role in self.stats else 1.0

    def weights(self) -> dict[str, float]:
        return {role: s.weight for role, s in self.stats.items()}

    def update(self, role: str, score: float) -> RoleStats:
        """Apply one score in [-1, 1]: w *= exp(eta * score), clamped."""
        s = self._get(role)
        s.weight = max(self.w_min, min(self.w_max, s.weight * math.exp(self.eta * score)))
        hit = 1.0 if score > 0 else (0.0 if score < 0 else 0.5)
        s.ewma_hit = (1.0 - self.alpha) * s.ewma_hit + self.alpha * hit
        s.n_scored += 1
        s.last_score = float(score)
        return s

    def track_record(self) -> dict[str, Any]:
        """Compact summary injected into the swarm observation."""
        return {
            "note": (
                "Per-role historical reliability from scored past rounds. weight is the "
                "multiplicative-weights influence (1.0 = neutral); hit_rate is an EWMA of "
                "outcomes (0.5 = coin-flip); n_scored is how many votes were scored."
            ),
            "roles": {
                role: {
                    "weight": round(s.weight, 4),
                    "hit_rate": round(s.ewma_hit, 4),
                    "n_scored": s.n_scored,
                }
                for role, s in sorted(self.stats.items())
            },
        }

    # ---- persistence ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"roles": {role: asdict(s) for role, s in self.stats.items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WeightTracker":
        stats = {role: RoleStats(**raw) for role, raw in d.get("roles", {}).items()}
        return cls(stats=stats)


# ---------- weighted vote tally ------------------------------------------------

def _field(vote: Any, name: str) -> Any:
    if isinstance(vote, Mapping):
        return vote[name]
    return getattr(vote, name)


def weighted_tally(votes: Iterable[Any], weights: Mapping[str, float]) -> dict[str, float]:
    """Sum weight(role) * confidence per action over the role votes.

    Votes may be AgentVote objects or dicts with role/action/confidence.
    Unknown roles default to weight 1.0.
    """
    tally = {"buy_yes": 0.0, "buy_no": 0.0, "hold": 0.0}
    for vote in votes:
        action = _field(vote, "action")
        if action not in tally:
            continue
        w = weights.get(_field(vote, "role"), 1.0)
        tally[action] += w * max(0.0, min(1.0, float(_field(vote, "confidence"))))
    return tally


def decision_margin(tally: Mapping[str, float], action: str) -> float:
    """How strongly the weighted tally backs a directional action, in [-1, 1].

    (support - opposition) / total weighted confidence. Returns 0.0 for
    hold or an empty tally.
    """
    if action not in ("buy_yes", "buy_no"):
        return 0.0
    total = sum(tally.values())
    if total <= 0:
        return 0.0
    opposite = "buy_no" if action == "buy_yes" else "buy_yes"
    return (tally[action] - tally[opposite]) / total


# ---------- position sizing -----------------------------------------------------

def size_trade(
    cash: float,
    confidence: float,
    margin: float,
    base_frac: float = 0.05,
    max_frac: float = 0.10,
    min_ticket: float = 5.0,
) -> float:
    """Heuristic ticket size in USDC.

    base_frac of cash, scaled by the arbitrator's confidence and by how
    strongly the reliability-weighted tally agrees (0.5x when the tally is
    neutral or against, up to 1.5x at full agreement), capped at max_frac
    of cash. Returns 0.0 below min_ticket -- not worth the fill.
    """
    if cash <= 0 or confidence <= 0:
        return 0.0
    frac = base_frac * max(0.0, min(1.0, confidence)) * (0.5 + max(0.0, margin))
    usdc = min(frac, max_frac) * cash
    return usdc if usdc >= min_ticket else 0.0
