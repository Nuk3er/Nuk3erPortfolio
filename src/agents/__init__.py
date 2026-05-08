class AgentSwarm:
    """Phase 3 placeholder: six Gemini-powered agents (free tier only).

    Planned roles: momentum, mean-reversion, orderbook, sentiment, risk,
    arbitrator. Each receives the same tick payload and votes; the
    arbitrator reconciles into a single paper-trade decision.
    """

    def vote(self, *args, **kwargs):
        raise NotImplementedError("AgentSwarm is scheduled for Phase 3.")
