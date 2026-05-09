import json
from pathlib import Path

import pytest

from src.agents.swarm import (
    AgentSwarm,
    AgentVote,
    ROLES,
    _coerce_vote,
)


class StubClient:
    """Records calls and returns canned responses by role keyword."""

    def __init__(self, responses_by_role: dict[str, dict]):
        self._responses = responses_by_role
        self.calls: list[tuple[str, str]] = []

    def generate_vote(self, system: str, user: str) -> dict:
        self.calls.append((system, user))
        # Identify which role this is by the leading word of system_prompt; the
        # arbitrator has a distinctive token.
        if "ARBITRATOR" in system:
            return self._responses["arbitrator"]
        for role, prompt in ROLES.items():
            if system == prompt:
                return self._responses[role]
        raise AssertionError(f"unexpected system prompt: {system[:50]}")


def _vote(action="hold", confidence=0.4, rationale="x"):
    return {"action": action, "confidence": confidence, "rationale": rationale}


def test_swarm_calls_each_role_then_arbitrator():
    responses = {role: _vote("buy_yes", 0.6, role) for role in ROLES}
    responses["arbitrator"] = _vote("buy_yes", 0.8, "majority for yes")
    client = StubClient(responses)
    swarm = AgentSwarm(client)

    result = swarm.vote({"hello": "world"})

    # 5 role votes + 1 arbitrator = 6 calls
    assert len(client.calls) == 6
    assert [v.role for v in result.votes] == list(ROLES.keys())
    assert all(v.action == "buy_yes" for v in result.votes)
    assert result.final.role == "arbitrator"
    assert result.final.action == "buy_yes"
    assert result.final.confidence == pytest.approx(0.8)
    # Arbitrator must have seen the prior votes in its user message.
    arb_user = client.calls[-1][1]
    assert "Role-agent votes" in arb_user
    assert "buy_yes" in arb_user


def test_swarm_passes_observation_to_every_agent():
    responses = {role: _vote() for role in ROLES}
    responses["arbitrator"] = _vote()
    client = StubClient(responses)
    swarm = AgentSwarm(client)

    obs = {"polymarket": {"slug": "demo"}, "marker": "abc-123"}
    swarm.vote(obs)

    for system, user in client.calls:
        assert "abc-123" in user, f"observation marker missing in {system[:30]!r} call"


def test_coerce_vote_clips_and_defaults():
    bad = {"action": "BUY_YES", "confidence": 1.7, "rationale": "ok"}
    v = _coerce_vote("momentum", bad)
    # action lowercased and validated against the allowed set
    assert v.action == "buy_yes"
    assert v.confidence == 1.0  # clipped

    junk = {"action": "yolo", "confidence": "abc"}
    v2 = _coerce_vote("risk", junk)
    assert v2.action == "hold"
    assert v2.confidence == 0.0
    assert v2.rationale == ""


def test_coerce_vote_truncates_long_rationale():
    huge = {"action": "hold", "confidence": 0.5, "rationale": "x" * 5000}
    v = _coerce_vote("risk", huge)
    assert len(v.rationale) == 1000


def test_swarm_result_to_dict_round_trip():
    responses = {role: _vote("buy_no", 0.3, "r") for role in ROLES}
    responses["arbitrator"] = _vote("hold", 0.5, "tied")
    swarm = AgentSwarm(StubClient(responses))
    result = swarm.vote({"foo": 1})
    serialised = json.dumps(result.to_dict())
    roundtrip = json.loads(serialised)
    assert roundtrip["final"]["action"] == "hold"
    assert len(roundtrip["votes"]) == 5
    assert roundtrip["observation"] == {"foo": 1}


def test_swarm_handles_malformed_responses_without_crashing():
    responses = {role: {"action": "garbage"} for role in ROLES}  # missing fields
    responses["arbitrator"] = {"action": "garbage"}
    swarm = AgentSwarm(StubClient(responses))
    result = swarm.vote({})
    assert all(v.action == "hold" for v in result.votes)
    assert result.final.action == "hold"
    assert all(v.confidence == 0.0 for v in result.votes)


def test_payload_recent_eth_summary_handles_empty_logs(tmp_path: Path):
    from src.agents.payload import _recent_eth_summary
    out = _recent_eth_summary(tmp_path)
    assert out["available"] is False


def test_payload_recent_eth_summary_with_data(tmp_path: Path):
    from src.agents.payload import _recent_eth_summary
    log = tmp_path / "ticks-2026-05-09.jsonl"
    with log.open("w") as f:
        for i in range(120):
            f.write(json.dumps({"ts": float(i), "eth": {"mid": 3000.0 + i}}) + "\n")
    out = _recent_eth_summary(tmp_path, window=60)
    assert out["available"] is True
    assert out["n_ticks"] == 60
    assert out["last_mid"] == 3119.0
    assert out["min_mid"] == 3060.0
    assert out["max_mid"] == 3119.0


def test_payload_mirofish_summary_too_few_ticks(tmp_path: Path):
    from src.agents.payload import _mirofish_summary
    log = tmp_path / "ticks-2026-05-09.jsonl"
    with log.open("w") as f:
        for i in range(5):
            f.write(json.dumps({"ts": float(i * 5), "eth": {"mid": 3000.0}}) + "\n")
    out = _mirofish_summary(tmp_path, horizon_sec=600.0, thresholds=[3000.0])
    assert out["available"] is False


def test_arbitrator_sees_role_votes_in_user_message():
    """Regression: arbitrator must receive the five role votes verbatim."""
    responses = {role: _vote(action="buy_yes" if role == "momentum" else "hold",
                              confidence=0.7, rationale=f"{role}-says") for role in ROLES}
    responses["arbitrator"] = _vote("buy_yes", 0.6, "agreed with momentum")
    client = StubClient(responses)
    swarm = AgentSwarm(client)
    swarm.vote({"slug": "demo"})

    arb_user = client.calls[-1][1]
    # All five role names should appear in the arbitrator's prompt.
    for role in ROLES:
        assert role in arb_user
    assert "momentum-says" in arb_user
