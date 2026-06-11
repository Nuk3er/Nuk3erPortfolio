"""Phase 3: six-agent swarm built on Gemini's free tier.

Five role agents (momentum, mean-reversion, orderbook, sentiment, risk)
each see the same observation and vote independently. A sixth "arbitrator"
agent then sees all five votes plus the observation and produces the final
swarm decision.

Designed for *on-demand* invocation -- one CLI call = one round of six
Gemini requests. Per-tick voting at 5 s would blow past Gemini Flash's
free-tier 10-RPM limit; the user is expected to schedule rounds at a
sensible cadence.

Public API:
    AgentSwarm                       orchestrator
    GeminiClient (Protocol)          inject your own for tests
    GoogleGeminiClient               default impl backed by google-genai
    ROLES                            mapping of role name -> prompt template
    AgentVote, SwarmResult           result dataclasses
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Protocol

DEFAULT_MODEL = "gemini-2.5-flash"

VOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["buy_yes", "buy_no", "hold"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "rationale": {"type": "string"},
    },
    "required": ["action", "confidence", "rationale"],
}


# ---------- role prompts ----------------------------------------------------

ROLES: dict[str, str] = {
    "momentum": (
        "You are a MOMENTUM trader. Look only at the recent ETH price trajectory in the "
        "observation. If ETH has been rising, lean toward whichever Polymarket outcome "
        "(YES or NO) benefits from continued price increase. If falling, lean the other way. "
        "If the trajectory is flat or noisy, return 'hold'."
    ),
    "mean_reversion": (
        "You are a MEAN-REVERSION trader. Look at how far the latest ETH mid is from the "
        "longer-window mean in the observation. Bet that the next move will be back toward "
        "the mean. If ETH is near the mean, return 'hold'."
    ),
    "orderbook": (
        "You are an ORDERBOOK trader. Look only at the Polymarket book depth and best "
        "bid/ask for each outcome. If one side has noticeably thinner asks (cheaper to lift) "
        "and a tighter spread, prefer buying that side. If both sides are symmetric, 'hold'."
    ),
    "sentiment": (
        "You are a MISPRICING trader. Compare the MiroFish-projected probability that ETH "
        "exceeds each Polymarket strike (in the observation) to the implied probability from "
        "the YES price. If MiroFish thinks YES is materially more likely than the market "
        "implies, buy YES. If less likely, buy NO. Otherwise 'hold'."
    ),
    "risk": (
        "You are a RISK manager. The swarm is paper-only but you behave as if real. If "
        "MiroFish-implied volatility is high relative to the price gap between the two "
        "Polymarket outcomes, return 'hold' regardless of direction. You are conservative "
        "by default."
    ),
}

ARBITRATOR_PROMPT = (
    "You are the ARBITRATOR. Five role agents each voted independently on the same "
    "observation. Their votes are provided. Produce the final swarm decision. Weight "
    "agreement: if multiple agents agree, lean their way. Risk's 'hold' is a strong veto "
    "unless three other agents agree on a direction. Confidence should reflect how united "
    "the swarm was. If the observation includes a swarm_track_record section, treat it as "
    "each role's historical reliability: favour roles with a high hit_rate over many scored "
    "rounds and discount persistently wrong ones."
)


# ---------- data shapes -----------------------------------------------------

@dataclass(frozen=True)
class AgentVote:
    role: str
    action: str
    confidence: float
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SwarmResult:
    votes: list[AgentVote]
    final: AgentVote
    observation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "votes": [v.to_dict() for v in self.votes],
            "final": self.final.to_dict(),
            "observation": self.observation,
        }


# ---------- client protocol -------------------------------------------------

class GeminiClient(Protocol):
    """Minimal interface the swarm needs from a Gemini client.

    Implementations must return a JSON-serialisable dict matching VOTE_SCHEMA.
    """
    def generate_vote(self, system: str, user: str) -> dict: ...


class GoogleGeminiClient:
    """Default GeminiClient backed by the google-genai SDK.

    Instantiation is lazy so import-time errors don't break tests that
    inject a stub client. Reads GEMINI_API_KEY from the environment.
    """

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None):
        from google import genai  # local import: keep top-level cheap
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY not set. Get a free key at "
                "https://aistudio.google.com/app/apikey and add it to .env."
            )
        self._client = genai.Client(api_key=key)
        self._model = model
        self._types = types

    def generate_vote(self, system: str, user: str) -> dict:
        cfg = self._types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=VOTE_SCHEMA,
            temperature=0.4,
        )
        resp = self._client.models.generate_content(
            model=self._model, contents=user, config=cfg
        )
        return json.loads(resp.text)


# ---------- swarm -----------------------------------------------------------

def _coerce_vote(role: str, raw: dict) -> AgentVote:
    """Defensively normalise a model response into an AgentVote."""
    action = str(raw.get("action", "hold")).lower()
    if action not in {"buy_yes", "buy_no", "hold"}:
        action = "hold"
    try:
        confidence = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    rationale = str(raw.get("rationale", ""))[:1000]
    return AgentVote(role=role, action=action, confidence=confidence, rationale=rationale)


class AgentSwarm:
    """Six-agent voting swarm. Inject a GeminiClient for tests."""

    def __init__(self, client: GeminiClient, roles: dict[str, str] | None = None):
        self._client = client
        self._roles = roles if roles is not None else ROLES

    def vote(self, observation: dict[str, Any]) -> SwarmResult:
        obs_json = json.dumps(observation, default=str, indent=2)
        votes: list[AgentVote] = []
        for role, system_prompt in self._roles.items():
            raw = self._client.generate_vote(
                system=system_prompt,
                user=f"Observation:\n{obs_json}\n\nReturn your vote as JSON.",
            )
            votes.append(_coerce_vote(role, raw))

        arb_user = (
            f"Observation:\n{obs_json}\n\n"
            f"Role-agent votes:\n{json.dumps([v.to_dict() for v in votes], indent=2)}\n\n"
            "Return the final swarm vote as JSON."
        )
        raw_final = self._client.generate_vote(system=ARBITRATOR_PROMPT, user=arb_user)
        final = _coerce_vote("arbitrator", raw_final)
        return SwarmResult(votes=votes, final=final, observation=observation)
