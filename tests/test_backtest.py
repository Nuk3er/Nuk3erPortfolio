import json
from pathlib import Path

import pytest

from src.agents.swarm import ROLES, AgentVote, SwarmResult
from src.backtest.engine import Backtester, load_ticks, outcome_for_action
from src.backtest.heuristic import HeuristicSwarm


# ---------- fixtures ----------------------------------------------------------

def _book(token_id: str, bid: float | None, ask: float | None, ts: float) -> dict:
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None
    return {
        "token_id": token_id,
        "best_bid": bid,
        "best_ask": ask,
        "mid": mid,
        "depth": {"bids": 5, "asks": 5},
        "ts": ts,
    }


def _tick(
    ts: float,
    eth_mid: float,
    yes: tuple[float, float] = (0.54, 0.56),
    no: tuple[float, float] = (0.43, 0.45),
    outcomes: tuple[str, str] = ("Yes", "No"),
    slug: str = "demo-market",
) -> dict:
    return {
        "ts": ts,
        "eth": {"source": "binance", "symbol": "ETHUSDT",
                "bid": eth_mid - 0.5, "ask": eth_mid + 0.5, "mid": eth_mid, "ts": ts},
        "polymarket": {
            "slug": slug,
            "question": "Will ETH close above $3500?",
            "books": {
                outcomes[0]: _book("tok-yes", yes[0], yes[1], ts),
                outcomes[1]: _book("tok-no", no[0], no[1], ts),
            },
        },
    }


def _ticks(n: int = 100, dt: float = 5.0, s0: float = 3000.0, slope: float = 1.0, **kw):
    return [_tick(i * dt, s0 + slope * i, **kw) for i in range(n)]


def _stub_vote_fn(action: str, confidence: float = 0.8):
    def vote(obs: dict) -> SwarmResult:
        final = AgentVote("arbitrator", action, confidence, "stub")
        return SwarmResult(votes=[], final=final, observation=obs)
    return vote


# ---------- load_ticks ----------------------------------------------------------

def test_load_ticks_merges_sorts_and_skips_garbage(tmp_path: Path):
    (tmp_path / "ticks-2026-06-02.jsonl").write_text(
        json.dumps({"ts": 100.0, "eth": {"mid": 3001.0}}) + "\n"
        + "not json at all\n"
        + json.dumps({"ts": 110.0, "eth": {"mid": 3002.0}}) + "\n"
        + json.dumps({"eth": {"mid": 9999.0}}) + "\n"          # no ts
        + json.dumps({"ts": "nan-ish", "eth": {}}) + "\n"
    )
    (tmp_path / "ticks-2026-06-01.jsonl").write_text(
        json.dumps({"ts": 50.0, "eth": {"mid": 3000.0}}) + "\n"
    )
    ticks = load_ticks(tmp_path)
    assert [t["ts"] for t in ticks] == [50.0, 100.0, 110.0]


def test_load_ticks_empty_or_missing_dir(tmp_path: Path):
    assert load_ticks(tmp_path) == []
    assert load_ticks(tmp_path / "nope") == []


# ---------- outcome mapping -----------------------------------------------------

def test_outcome_for_action_prefers_literal_yes_no():
    assert outcome_for_action(["No", "Yes"], "buy_yes") == "Yes"
    assert outcome_for_action(["No", "Yes"], "buy_no") == "No"


def test_outcome_for_action_falls_back_to_order():
    assert outcome_for_action(["Up", "Down"], "buy_yes") == "Up"
    assert outcome_for_action(["Up", "Down"], "buy_no") == "Down"
    assert outcome_for_action(["Only"], "buy_no") is None


# ---------- replay: execution ----------------------------------------------------

def test_replay_buys_on_buy_yes():
    bt = Backtester(_stub_vote_fn("buy_yes"), decide_every_sec=50.0,
                    usdc_per_trade=25.0, mirofish_paths=200)
    result = bt.replay(_ticks(100))

    # ticks at 0..495 step 5, decisions at 0, 50, ..., 450
    assert result.n_ticks == 100
    assert result.n_decisions == 10
    assert all(d.executed for d in result.decisions)
    assert result.n_fills == 10

    # every buy fills entirely at the 0.56 best ask
    mark = result.final_mark
    assert mark["cash"] == pytest.approx(1000.0 - 10 * 25.0)
    pos = mark["positions"][0]
    assert pos["outcome"] == "Yes"
    assert pos["shares"] == pytest.approx(10 * 25.0 / 0.56)
    assert pos["avg_cost"] == pytest.approx(0.56)

    # equity marks against the 0.55 yes mid
    assert len(result.equity_curve) == 10
    assert result.equity_curve[0]["equity"] == pytest.approx(975.0 + (25.0 / 0.56) * 0.55)

    # result must be JSON-serialisable for the CLI
    json.dumps(result.to_dict())


def test_replay_hold_executes_nothing():
    bt = Backtester(_stub_vote_fn("hold"), decide_every_sec=50.0, mirofish_paths=200)
    result = bt.replay(_ticks(100))
    assert result.n_decisions == 10
    assert result.n_fills == 0
    assert all(not d.executed and d.reason == "hold" for d in result.decisions)
    assert result.final_mark["cash"] == pytest.approx(1000.0)
    assert result.final_mark["total_pnl"] == pytest.approx(0.0)


def test_replay_flip_sells_opposite_side_first():
    actions = iter(["buy_yes", "buy_no"])

    def vote(obs):
        return SwarmResult(votes=[], final=AgentVote("arbitrator", next(actions), 0.7, "flip"),
                           observation=obs)

    bt = Backtester(vote, decide_every_sec=50.0, usdc_per_trade=25.0, mirofish_paths=200)
    result = bt.replay(_ticks(20))  # ticks 0..95 -> decisions at 0 and 50

    assert result.n_decisions == 2
    first, second = result.decisions
    assert first.flip_fill is None
    assert second.flip_fill is not None
    assert second.flip_fill["side"] == "sell"
    assert second.flip_fill["outcome"] == "Yes"
    assert second.fill["outcome"] == "No"
    assert result.n_fills == 3  # buy yes, sell yes, buy no

    # bought yes at 0.56, dumped at the 0.54 bid: realize 25 * (0.54/0.56 - 1)
    expected_loss = 25.0 * (0.54 / 0.56 - 1.0)
    assert result.final_mark["realized_pnl"] == pytest.approx(expected_loss)
    positions = result.final_mark["positions"]
    assert len(positions) == 1 and positions[0]["outcome"] == "No"


def test_replay_skips_buy_when_cash_short():
    bt = Backtester(_stub_vote_fn("buy_yes"), decide_every_sec=50.0,
                    usdc_per_trade=25.0, starting_cash=30.0, mirofish_paths=200)
    result = bt.replay(_ticks(100))
    assert result.decisions[0].executed
    assert all(d.reason == "insufficient_cash" for d in result.decisions[1:])
    assert result.n_fills == 1
    assert result.final_mark["cash"] == pytest.approx(5.0)


def test_replay_waits_for_valid_books():
    ticks = _ticks(30, dt=5.0)
    ticks[10]["polymarket"] = {"error": "HTTPError('boom')"}  # ts == 50
    bt = Backtester(_stub_vote_fn("hold"), decide_every_sec=50.0, mirofish_paths=200)
    result = bt.replay(ticks)
    # decision due at 50 slips to the next tick with a usable book (55)
    assert [d.ts for d in result.decisions[:3]] == [0.0, 55.0, 105.0]


def test_replay_maps_buy_yes_onto_first_outcome_label():
    ticks = _ticks(20, outcomes=("Up", "Down"))
    bt = Backtester(_stub_vote_fn("buy_yes"), decide_every_sec=1000.0, mirofish_paths=200)
    result = bt.replay(ticks)
    assert result.final_mark["positions"][0]["outcome"] == "Up"


# ---------- replay: observation hygiene -------------------------------------------

def test_replay_observation_has_no_lookahead():
    captured: list[dict] = []

    def vote(obs):
        captured.append(obs)
        return SwarmResult(votes=[], final=AgentVote("arbitrator", "hold", 0.5, "x"),
                           observation=obs)

    bt = Backtester(vote, decide_every_sec=250.0, thresholds=[3500.0], mirofish_paths=200)
    bt.replay(_ticks(100))  # mids 3000..3099; decisions at ts 0 and 250

    assert len(captured) == 2
    first, second = captured
    assert first["backtest_ts"] == 0.0
    assert second["backtest_ts"] == 250.0
    # at ts 250 the engine has seen ticks 0..50, so last mid is 3050 -- not 3099
    assert second["eth_recent"]["last_mid"] == pytest.approx(3050.0)
    # one tick of history is too few for a GBM fit; 51 ticks is plenty
    assert first["mirofish"]["available"] is False
    assert second["mirofish"]["available"] is True
    assert second["mirofish"]["prob_above"].keys() == {3500.0}
    # shape parity with the live payload
    assert second["polymarket"]["outcomes"] == ["Yes", "No"]
    assert second["eth_spot_now"]["mid"] == pytest.approx(3050.0)


# ---------- heuristic swarm ---------------------------------------------------------

def _obs(
    *,
    first: float = 3000.0,
    last: float = 3000.0,
    mean: float = 3000.0,
    yes: tuple[float, float] = (0.54, 0.56),
    no: tuple[float, float] = (0.43, 0.45),
    p_above: float | None = None,
    sigma_annual: float = 0.5,
    threshold: float = 3500.0,
) -> dict:
    books = {
        "Yes": _book("tok-yes", yes[0], yes[1], 0.0),
        "No": _book("tok-no", no[0], no[1], 0.0),
    }
    mirofish: dict = {"available": False, "reason": "test"}
    if p_above is not None:
        mirofish = {
            "available": True,
            "params": {"sigma_annual": sigma_annual},
            "prob_above": {threshold: p_above},
        }
    return {
        "polymarket": {"slug": "demo", "question": "?",
                       "outcomes": ["Yes", "No"], "books": books},
        "eth_recent": {"available": True, "first_mid": first,
                       "last_mid": last, "mean_mid": mean},
        "mirofish": mirofish,
        "thresholds": [threshold],
        "horizon_sec": 86_400.0,
    }


def test_heuristic_roles_match_gemini_roles():
    result = HeuristicSwarm().vote({})
    assert [v.role for v in result.votes] == list(ROLES.keys())
    assert result.final.role == "arbitrator"


def test_heuristic_holds_on_empty_observation():
    result = HeuristicSwarm().vote({})
    assert all(v.action == "hold" for v in result.votes)
    assert result.final.action == "hold"


def test_heuristic_role_directions():
    # rising window, last stretched above the mean, YES book tighter,
    # MiroFish thinks YES is cheap, vol calm
    obs = _obs(first=3000.0, last=3030.0, mean=3010.0,
               no=(0.40, 0.45), p_above=0.70, sigma_annual=0.5)
    by_role = {v.role: v for v in HeuristicSwarm().vote(obs).votes}
    assert by_role["momentum"].action == "buy_yes"
    assert by_role["mean_reversion"].action == "buy_no"
    assert by_role["orderbook"].action == "buy_yes"  # 0.02 spread vs 0.05
    assert by_role["sentiment"].action == "buy_yes"  # 0.70 vs 0.55 implied
    assert by_role["risk"].action == "hold"


def test_heuristic_sentiment_sells_rich_yes():
    obs = _obs(p_above=0.40)  # implied 0.55, model 0.40 -> YES rich
    by_role = {v.role: v for v in HeuristicSwarm().vote(obs).votes}
    assert by_role["sentiment"].action == "buy_no"


def test_risk_veto_blocks_two_vote_majority():
    # momentum + orderbook say yes, everything else neutral, vol way too high
    obs = _obs(first=2990.0, last=3000.0, mean=2999.0,
               no=(0.40, 0.45), p_above=0.55, sigma_annual=2.0)
    result = HeuristicSwarm().vote(obs)
    directional = [v for v in result.votes if v.action == "buy_yes"]
    assert len(directional) == 2
    assert result.final.action == "hold"
    assert "veto" in result.final.rationale

    # same setup with calm vol: no veto, majority carries
    calm = _obs(first=2990.0, last=3000.0, mean=2999.0,
                no=(0.40, 0.45), p_above=0.55, sigma_annual=0.5)
    assert HeuristicSwarm().vote(calm).final.action == "buy_yes"


def test_three_votes_override_risk_veto():
    # momentum + orderbook + sentiment all yes despite high vol
    obs = _obs(first=2990.0, last=3000.0, mean=2999.0,
               no=(0.40, 0.45), p_above=0.75, sigma_annual=2.0)
    result = HeuristicSwarm().vote(obs)
    assert sum(v.action == "buy_yes" for v in result.votes) == 3
    assert result.final.action == "buy_yes"


def test_arbitrator_holds_on_split_vote():
    # momentum yes vs mean-reversion no, nothing else directional
    obs = _obs(first=3000.0, last=3030.0, mean=3010.0, p_above=0.55)
    result = HeuristicSwarm().vote(obs)
    assert result.final.action == "hold"


# ---------- CLI -----------------------------------------------------------------

def test_cli_replays_logs_offline(tmp_path: Path, capsys):
    from src.backtest.__main__ import main

    log = tmp_path / "ticks-2026-06-09.jsonl"
    with log.open("w") as f:
        for tick in _ticks(100):
            f.write(json.dumps(tick) + "\n")

    rc = main(["--log-dir", str(tmp_path), "--every", "50",
               "--threshold", "3500", "--paths", "200"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_ticks"] == 100
    assert out["n_decisions"] == 10
    assert len(out["equity_curve"]) == 10
    assert "final_mark" in out


def test_cli_errors_on_empty_log_dir(tmp_path: Path, capsys):
    from src.backtest.__main__ import main

    rc = main(["--log-dir", str(tmp_path)])
    assert rc == 1
    assert "no ticks found" in capsys.readouterr().err
