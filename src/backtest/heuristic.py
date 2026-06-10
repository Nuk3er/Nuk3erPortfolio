"""Offline rule-based stand-in for the Gemini swarm.

Implements the same six-role voting contract as src.agents.AgentSwarm --
five role votes plus an arbitrator -- with deterministic arithmetic
instead of LLM calls, so `python -m src.backtest` can replay days of
ticks without an API key or rate limits. It also doubles as a baseline:
if the Gemini swarm can't beat these five if-statements, it isn't
adding signal.

Each rule is the literal-minded reading of the corresponding prompt in
src.agents.swarm.ROLES, restricted to what top-of-book tick logs carry
(no level sizes, so the orderbook role uses spread asymmetry as its
thinness proxy).
"""

from __future__ import annotations

from typing import Any

from src.agents.swarm import ROLES, AgentVote, SwarmResult
from src.backtest.engine import outcome_for_action

REL_MOVE_MIN = 0.001        # momentum / mean-reversion dead zone: 0.1 %
MISPRICE_EDGE_MIN = 0.05    # sentiment needs a >=5 ppt model-vs-market gap
SPREAD_ASYMMETRY = 0.8      # orderbook: one spread must be < 80 % of the other
HIGH_VOL_ANNUAL = 1.5       # risk vetoes when annualised sigma > 150 %
RISK_VETO_CONFIDENCE = 0.7  # risk holds at/above this veto a 2-vote majority


def _confidence(magnitude: float, scale: float) -> float:
    """Map a signal magnitude to (0.2, 0.9]; `scale` saturates the signal."""
    return min(0.9, 0.2 + 0.7 * min(1.0, magnitude / scale))


def _book_for(obs: dict, action: str) -> dict | None:
    pm = obs.get("polymarket") or {}
    books = pm.get("books") or {}
    outcomes = pm.get("outcomes") or list(books.keys())
    outcome = outcome_for_action(list(outcomes), action)
    book = books.get(outcome)
    return book if isinstance(book, dict) else None


def _spread(book: dict | None) -> float | None:
    if not book:
        return None
    bid, ask = book.get("best_bid"), book.get("best_ask")
    if bid is None or ask is None:
        return None
    return float(ask) - float(bid)


# ---------- role rules --------------------------------------------------------

def _momentum(obs: dict) -> AgentVote:
    recent = obs.get("eth_recent") or {}
    if not recent.get("available"):
        return AgentVote("momentum", "hold", 0.0, "no recent ETH data")
    first, last = recent.get("first_mid", 0.0), recent.get("last_mid", 0.0)
    if first <= 0:
        return AgentVote("momentum", "hold", 0.0, "degenerate window")
    rel = (last - first) / first
    if rel > REL_MOVE_MIN:
        return AgentVote("momentum", "buy_yes", _confidence(abs(rel), 0.005),
                         f"ETH {rel:+.2%} over the window; ride the trend up")
    if rel < -REL_MOVE_MIN:
        return AgentVote("momentum", "buy_no", _confidence(abs(rel), 0.005),
                         f"ETH {rel:+.2%} over the window; ride the trend down")
    return AgentVote("momentum", "hold", 0.3, f"flat window ({rel:+.2%})")


def _mean_reversion(obs: dict) -> AgentVote:
    recent = obs.get("eth_recent") or {}
    if not recent.get("available"):
        return AgentVote("mean_reversion", "hold", 0.0, "no recent ETH data")
    mean, last = recent.get("mean_mid", 0.0), recent.get("last_mid", 0.0)
    if mean <= 0:
        return AgentVote("mean_reversion", "hold", 0.0, "degenerate window")
    dev = (last - mean) / mean
    if dev > REL_MOVE_MIN:
        return AgentVote("mean_reversion", "buy_no", _confidence(abs(dev), 0.005),
                         f"last mid {dev:+.2%} above window mean; expect pullback")
    if dev < -REL_MOVE_MIN:
        return AgentVote("mean_reversion", "buy_yes", _confidence(abs(dev), 0.005),
                         f"last mid {dev:+.2%} below window mean; expect bounce")
    return AgentVote("mean_reversion", "hold", 0.3, f"near the mean ({dev:+.2%})")


def _orderbook(obs: dict) -> AgentVote:
    yes_spread = _spread(_book_for(obs, "buy_yes"))
    no_spread = _spread(_book_for(obs, "buy_no"))
    if yes_spread is None or no_spread is None or yes_spread <= 0 or no_spread <= 0:
        return AgentVote("orderbook", "hold", 0.0, "incomplete books")
    if yes_spread < SPREAD_ASYMMETRY * no_spread:
        return AgentVote("orderbook", "buy_yes", 0.5,
                         f"YES spread {yes_spread:.3f} vs NO {no_spread:.3f}: cheaper to lift")
    if no_spread < SPREAD_ASYMMETRY * yes_spread:
        return AgentVote("orderbook", "buy_no", 0.5,
                         f"NO spread {no_spread:.3f} vs YES {yes_spread:.3f}: cheaper to lift")
    return AgentVote("orderbook", "hold", 0.3, "books roughly symmetric")


def _sentiment(obs: dict) -> AgentVote:
    mirofish = obs.get("mirofish") or {}
    thresholds = obs.get("thresholds") or []
    yes_book = _book_for(obs, "buy_yes")
    implied = yes_book.get("mid") if yes_book else None
    if not mirofish.get("available") or not thresholds or implied is None:
        return AgentVote("sentiment", "hold", 0.0, "no model probability or YES mid")
    p_model = (mirofish.get("prob_above") or {}).get(float(thresholds[0]))
    if p_model is None:
        return AgentVote("sentiment", "hold", 0.0, "threshold not scored by MiroFish")
    edge = float(p_model) - float(implied)
    if edge > MISPRICE_EDGE_MIN:
        return AgentVote("sentiment", "buy_yes", _confidence(abs(edge), 0.15),
                         f"MiroFish P={p_model:.2f} vs implied {implied:.2f}: YES cheap")
    if edge < -MISPRICE_EDGE_MIN:
        return AgentVote("sentiment", "buy_no", _confidence(abs(edge), 0.15),
                         f"MiroFish P={p_model:.2f} vs implied {implied:.2f}: YES rich")
    return AgentVote("sentiment", "hold", 0.3, f"edge {edge:+.2f} inside dead zone")


def _risk(obs: dict) -> AgentVote:
    mirofish = obs.get("mirofish") or {}
    if not mirofish.get("available"):
        return AgentVote("risk", "hold", 0.85, "no vol model; stand down")
    sigma_annual = float((mirofish.get("params") or {}).get("sigma_annual", 0.0))
    if sigma_annual > HIGH_VOL_ANNUAL:
        return AgentVote("risk", "hold", 0.9,
                         f"annualised vol {sigma_annual:.0%} above limit; veto")
    return AgentVote("risk", "hold", 0.3, f"annualised vol {sigma_annual:.0%} acceptable")


_RULES = {
    "momentum": _momentum,
    "mean_reversion": _mean_reversion,
    "orderbook": _orderbook,
    "sentiment": _sentiment,
    "risk": _risk,
}
assert set(_RULES) == set(ROLES), "heuristic roles drifted from src.agents.ROLES"


# ---------- arbitrator --------------------------------------------------------

def _arbitrate(votes: list[AgentVote]) -> AgentVote:
    """Majority vote with the same risk-veto rule the Gemini arbitrator is given."""
    yes = [v for v in votes if v.action == "buy_yes"]
    no = [v for v in votes if v.action == "buy_no"]
    risk = next(v for v in votes if v.role == "risk")
    veto = risk.action == "hold" and risk.confidence >= RISK_VETO_CONFIDENCE

    if len(yes) == len(no):
        return AgentVote("arbitrator", "hold", 0.5,
                         f"split vote ({len(yes)} yes vs {len(no)} no)")
    direction, backers = ("buy_yes", yes) if len(yes) > len(no) else ("buy_no", no)
    if len(backers) < 2:
        return AgentVote("arbitrator", "hold", 0.5,
                         f"only one agent voted {direction}; not enough agreement")
    if veto and len(backers) < 3:
        return AgentVote("arbitrator", "hold", risk.confidence,
                         f"risk veto: {risk.rationale}")
    conf = min(0.95, sum(v.confidence for v in backers) / len(backers))
    return AgentVote("arbitrator", direction, conf,
                     f"{len(backers)} of 5 voted {direction}: "
                     + "; ".join(f"{v.role}={v.confidence:.2f}" for v in backers))


# ---------- swarm -------------------------------------------------------------

class HeuristicSwarm:
    """Drop-in for AgentSwarm.vote: same SwarmResult shape, zero network."""

    def vote(self, observation: dict[str, Any]) -> SwarmResult:
        votes = [rule(observation) for rule in _RULES.values()]
        final = _arbitrate(votes)
        return SwarmResult(votes=votes, final=final, observation=observation)
