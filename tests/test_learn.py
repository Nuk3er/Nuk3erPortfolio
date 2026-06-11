import json
import math

import pytest

from src.learn.records import PredictionRecord, load_pending, resolve_due, save_pending
from src.learn.tracker import (
    RoleStats,
    WeightTracker,
    decision_margin,
    score_action,
    size_trade,
    weighted_tally,
)


# ---------- scoring rule ------------------------------------------------------

def test_score_buy_yes_directions():
    assert score_action("buy_yes", 0.8, +0.02) == pytest.approx(0.8)
    assert score_action("buy_yes", 0.8, -0.02) == pytest.approx(-0.8)
    assert score_action("buy_yes", 0.8, +0.001) == 0.0  # inside deadband


def test_score_buy_no_is_mirrored():
    assert score_action("buy_no", 0.5, -0.02) == pytest.approx(0.5)
    assert score_action("buy_no", 0.5, +0.02) == pytest.approx(-0.5)


def test_score_hold_rewards_chop_penalises_moves():
    assert score_action("hold", 0.6, 0.0) == pytest.approx(0.3)     # 0.5 * conf
    assert score_action("hold", 0.6, 0.02) == pytest.approx(-0.15)  # -0.25 * conf


def test_score_scales_with_confidence_and_clips():
    assert score_action("buy_yes", 0.0, 0.5) == 0.0
    assert score_action("buy_yes", 7.0, 0.5) == pytest.approx(1.0)  # conf clipped to 1


def test_score_unknown_action_raises():
    with pytest.raises(ValueError):
        score_action("yolo", 0.5, 0.1)


# ---------- weight tracker -----------------------------------------------------

def test_update_moves_weight_multiplicatively():
    t = WeightTracker()
    s = t.update("momentum", 1.0)
    assert s.weight == pytest.approx(math.exp(0.35))
    s2 = t.update("risk", -1.0)
    assert s2.weight == pytest.approx(math.exp(-0.35))
    assert t.weight("never_seen") == 1.0


def test_weights_are_clamped():
    t = WeightTracker()
    for _ in range(30):
        t.update("hot", 1.0)
        t.update("cold", -1.0)
    assert t.weight("hot") == pytest.approx(4.0)
    assert t.weight("cold") == pytest.approx(0.25)


def test_ewma_hit_rate_moves_toward_outcomes():
    t = WeightTracker()
    s = t.update("momentum", 0.7)          # a win
    assert s.ewma_hit == pytest.approx(0.8 * 0.5 + 0.2 * 1.0)
    s = t.update("momentum", -0.1)         # a loss
    assert s.ewma_hit == pytest.approx(0.8 * 0.6 + 0.2 * 0.0)
    assert s.n_scored == 2
    assert s.last_score == pytest.approx(-0.1)


def test_tracker_round_trips_through_dict():
    t = WeightTracker()
    t.update("momentum", 1.0)
    t.update("risk", -0.5)
    restored = WeightTracker.from_dict(json.loads(json.dumps(t.to_dict())))
    assert restored.weight("momentum") == pytest.approx(t.weight("momentum"))
    assert restored.stats["risk"].n_scored == 1


def test_track_record_payload_shape():
    t = WeightTracker(stats={"momentum": RoleStats(weight=2.0, n_scored=5, ewma_hit=0.7)})
    payload = t.track_record()
    assert payload["roles"]["momentum"] == {"weight": 2.0, "hit_rate": 0.7, "n_scored": 5}
    assert "note" in payload


# ---------- tally / margin / sizing ----------------------------------------------

def test_weighted_tally_uses_weights_and_clips_confidence():
    votes = [
        {"role": "a", "action": "buy_yes", "confidence": 0.5},
        {"role": "b", "action": "buy_no", "confidence": 1.0},
        {"role": "c", "action": "hold", "confidence": 2.0},   # clipped to 1
        {"role": "d", "action": "garbage", "confidence": 1.0},  # ignored
    ]
    tally = weighted_tally(votes, {"a": 2.0})
    assert tally == {"buy_yes": 1.0, "buy_no": 1.0, "hold": 1.0}


def test_decision_margin():
    tally = {"buy_yes": 3.0, "buy_no": 1.0, "hold": 1.0}
    assert decision_margin(tally, "buy_yes") == pytest.approx(0.4)
    assert decision_margin(tally, "buy_no") == pytest.approx(-0.4)
    assert decision_margin(tally, "hold") == 0.0
    assert decision_margin({"buy_yes": 0.0, "buy_no": 0.0, "hold": 0.0}, "buy_yes") == 0.0


def test_size_trade_scales_and_respects_min_ticket_and_cap():
    # base 5% x conf 0.8 x (0.5 + 0.5) = 4% of 1000 = 40
    assert size_trade(1_000.0, 0.8, 0.5) == pytest.approx(40.0)
    # below the min ticket -> 0
    assert size_trade(100.0, 0.2, 0.0) == 0.0
    # capped at max_frac
    assert size_trade(1_000.0, 1.0, 1.0, base_frac=0.2, max_frac=0.10) == pytest.approx(100.0)
    assert size_trade(0.0, 1.0, 1.0) == 0.0


# ---------- prediction records ----------------------------------------------------

def _record(ts=0.0, horizon=3_600.0, yes_mid=0.50):
    return PredictionRecord(
        ts=ts, resolve_after_sec=horizon, yes_outcome="Yes", yes_mid=yes_mid,
        eth_mid=3_000.0,
        votes=[{"role": "momentum", "action": "buy_yes", "confidence": 0.8},
               {"role": "risk", "action": "hold", "confidence": 0.6}],
        final={"role": "arbitrator", "action": "buy_yes", "confidence": 0.7},
    )


def test_resolve_due_keeps_immature_records():
    pending, events, dropped = resolve_due([_record()], now=3_599.0, yes_mid_now=0.60)
    assert len(pending) == 1 and not events and not dropped


def test_resolve_due_scores_votes_and_final():
    pending, events, dropped = resolve_due([_record()], now=3_601.0, yes_mid_now=0.60)
    assert not pending and not dropped
    by_role = {e["role"]: e for e in events}
    assert set(by_role) == {"momentum", "risk", "arbitrator"}
    assert by_role["momentum"]["score"] == pytest.approx(0.8)   # buy_yes, mid rose
    assert by_role["risk"]["score"] == pytest.approx(-0.15)     # hold through a move
    assert by_role["arbitrator"]["delta"] == pytest.approx(0.10)


def test_resolve_due_waits_for_a_mid_then_drops_stale():
    pending, events, dropped = resolve_due([_record()], now=5_000.0, yes_mid_now=None)
    assert len(pending) == 1 and not events and not dropped
    pending, events, dropped = resolve_due([_record()], now=14_400.0, yes_mid_now=None)
    assert not pending and not events and len(dropped) == 1


def test_pending_store_round_trip(tmp_path):
    path = tmp_path / "pending.json"
    save_pending(path, [_record(ts=42.0)])
    loaded = load_pending(path)
    assert len(loaded) == 1
    assert loaded[0].ts == 42.0
    assert loaded[0].final["action"] == "buy_yes"
    assert load_pending(tmp_path / "missing.json") == []
