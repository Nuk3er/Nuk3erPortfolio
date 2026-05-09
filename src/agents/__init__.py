"""Phase 3: six-agent Gemini swarm.

See `src.agents.swarm` for the orchestrator and `src.agents.payload` for
the observation builder.
"""

from src.agents.swarm import (
    AgentSwarm,
    AgentVote,
    GeminiClient,
    GoogleGeminiClient,
    ROLES,
    SwarmResult,
)

__all__ = [
    "AgentSwarm",
    "AgentVote",
    "GeminiClient",
    "GoogleGeminiClient",
    "ROLES",
    "SwarmResult",
]
