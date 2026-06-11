import json

import pytest

from src.agents.swarm import ROLES, AgentVote, SwarmResult
from src.autopilot.runner import RoundConfig, Snapshot, execute_round, run_round
from src.learn.records import PredictionRecord
from src.learn.tracker import WeightTracker
from src.paper.ledger import Ledger

SLUG = "demo-market"


def make_books(yes_mid=0.50, depth=500.0, spread=0.02):
    half = spread / 2
    no_mid = 1.0 - yes_mid
    return {
        "Yes": {"token_id": "t-yes", "mid": yes_mid,
                "best_bid": yes_mid - half, "best_ask": yes_mid + half,
                "bids": [(yes_mid - half, depth)], "asks": [(yes_mid + half, depth)]},
        "No": {"token_id": "t-no", "mid": no_mid,
               "best_bid": no_mid - half, "best_ask": no_mid + half,
               "bids": [(no_mid - half, depth)], "asks": [(no_mid + half, depth)]},
    }


def make_snapshot(ts=1_000.0, yes_mid=0.50, books=None):
    books = books if books is not None else make_books(yes_mid)
    return Snapshot(
        ts=ts, slug=SLUG, question="Will ETH go up?",
        outcomes=["Yes", "No"], token_ids=["t-yes", "t-no"],
        books=books, eth_spot={"mid": 3_000.0},
        observation={"marker": "obs"},
    )


class CannedSwarm:
    """Stands in for AgentSwarm: returns a prebuilt result, records observations."""

    def __init__(self, final_action="buy_yes", final_conf=0.8,
                 vote_action="buy_yes", vote_conf=0.6):
        self.votes = [AgentVote(role=r, action=vote_action, confidence=vote_conf,
                                rationale=f"{r}-says") for r in ROLES]
        self.final = AgentVote(role="arbitrator", action=final_action,
                               confidence=final_conf, rationale="canned")
        self.observations: list[dict] = []

    def vote(self, observation):
        self.observations.append(observation)
        return SwarmResult(votes=self.votes, final=self.final, observation=observation)


def cfg(**overrides):
    return RoundConfig(market_slug=SLUG, **overrides)


# ---------- decision -> trade ----------------------------------------------------

def test_buy_yes_round_opens_position_and_records_prediction():
    snapshot = make_snapshot()
    ledger = Ledger()
    swarm = CannedSwarm()

    summary, events, pending = run_round(snapshot, ledger, WeightTracker(), [], swarm, cfg())

    assert summary["action"] == "buy_yes" and summary["reason"] is None
    # unanimous fresh swarm: margin 1.0 -> 5% x 0.8 x 1.5 = 6% of 1000 = $60
    assert summary["trade"]["cash_delta"] == pytest.approx(-60.0)
    assert ledger.positions[f"{SLUG}::Yes"].shares == pytest.approx(60.0 / 0.51)
    assert len(pending) == 1 and pending[0].yes_mid == 0.50
    assert not events
    assert summary["mark"]["n_positions"] == 1


def test_opposite_signal_rotates_out_of_held_side():
    snapshot = make_snapshot()
    ledger = Ledger()
    ledger.buy(SLUG, "No", "t-no", 100.0, snapshot.books["No"]["asks"])

    swarm = CannedSwarm(final_action="buy_yes", vote_action="buy_yes")
    summary, _, _ = run_round(snapshot, ledger, WeightTracker(), [], swarm, cfg())

    assert summary["rotation"]["side"] == "sell"
    assert summary["rotation"]["outcome"] == "No"
    assert f"{SLUG}::No" not in ledger.positions
    assert f"{SLUG}::Yes" in ledger.positions


def test_hold_final_trades_nothing_but_still_records():
    swarm = CannedSwarm(final_action="hold", vote_action="hold", vote_conf=0.5)
    summary, _, pending = run_round(make_snapshot(), Ledger(), WeightTracker(), [], swarm, cfg())
    assert summary["action"] == "hold" and summary["trade"] is None
    assert len(pending) == 1  # hold predictions still get scored later


def test_no_llm_round_skips_trading_but_still_learns():
    record = PredictionRecord(
        ts=1_000.0 - 7_200.0, resolve_after_sec=3_600.0, yes_outcome="Yes",
        yes_mid=0.40, eth_mid=None,
        votes=[{"role": "momentum", "action": "buy_yes", "confidence": 0.8},
               {"role": "mean_reversion", "action": "buy_no", "confidence": 0.8}],
        final={"role": "arbitrator", "action": "buy_yes", "confidence": 0.6},
    )
    tracker = WeightTracker()
    summary, events, pending = run_round(
        make_snapshot(yes_mid=0.50), Ledger(), tracker, [record], None, cfg(),
    )
    assert summary["reason"] == "no_llm" and summary["trade"] is None
    assert summary["resolved"] == 3 and not pending
    assert tracker.weight("momentum") > 1.0       # called the move up
    assert tracker.weight("mean_reversion") < 1.0  # faded it
    assert {e["role"] for e in events} == {"momentum", "mean_reversion", "arbitrator"}


def test_circuit_breaker_blocks_trading_below_drawdown_floor():
    ledger = Ledger(cash=400.0, starting_cash=1_000.0)
    swarm = CannedSwarm()
    summary, _, _ = run_round(make_snapshot(), ledger, WeightTracker(), [], swarm, cfg())
    assert summary["reason"] == "circuit_breaker"
    assert not swarm.observations  # swarm never called: no Gemini spend
    assert not ledger.positions


def test_empty_books_skip_round_safely():
    books = {
        "Yes": {"token_id": "t-yes", "mid": None, "best_bid": None, "best_ask": None,
                "bids": [], "asks": []},
        "No": {"token_id": "t-no", "mid": None, "best_bid": None, "best_ask": None,
               "bids": [], "asks": []},
    }
    summary, _, pending = run_round(
        make_snapshot(books=books), Ledger(), WeightTracker(), [], CannedSwarm(), cfg(),
    )
    assert summary["reason"] == "no_book" and summary["trade"] is None
    assert not pending  # no baseline mid to score against later


def test_swarm_sees_track_record_in_observation():
    tracker = WeightTracker()
    tracker.update("momentum", 1.0)
    swarm = CannedSwarm()
    run_round(make_snapshot(), Ledger(), tracker, [], swarm, cfg())
    obs = swarm.observations[0]
    assert obs["marker"] == "obs"  # original observation untouched
    assert "momentum" in obs["swarm_track_record"]["roles"]


# ---------- persistence across rounds ----------------------------------------------

def test_execute_round_persists_state_and_learns_across_rounds(tmp_path):
    config = cfg(state_dir=tmp_path)
    swarm = CannedSwarm()

    s1 = execute_round(config, make_snapshot(ts=1_000.0, yes_mid=0.50), swarm)
    assert s1["action"] == "buy_yes" and s1["resolved"] == 0
    assert (tmp_path / "paper.json").exists()
    assert (tmp_path / "pending.json").exists()
    assert not (tmp_path / "scores.jsonl").exists()

    # An hour later the YES mid has risen: round 1's votes resolve as wins.
    s2 = execute_round(config, make_snapshot(ts=1_000.0 + 3_700.0, yes_mid=0.60), swarm)
    assert s2["resolved"] == 6  # five roles + arbitrator
    weights = json.loads((tmp_path / "weights.json").read_text())["roles"]
    assert weights["momentum"]["weight"] > 1.0
    assert len((tmp_path / "scores.jsonl").read_text().splitlines()) == 6
    assert len((tmp_path / "rounds.jsonl").read_text().splitlines()) == 2

    ledger = json.loads((tmp_path / "paper.json").read_text())
    assert f"{SLUG}::Yes" in ledger["positions"]
    assert ledger["cash"] < 1_000.0 - 60.0  # bought in both rounds
