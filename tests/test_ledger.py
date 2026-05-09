import json
from pathlib import Path

import pytest

from src.paper.ledger import (
    Ledger,
    fill_market_buy,
    fill_market_sell,
    load,
    save,
)


# ---------- pure book-walker -----------------------------------------------

def test_buy_within_first_level():
    asks = [(0.40, 100.0), (0.42, 200.0)]
    shares, avg, fee = fill_market_buy(asks, budget_usdc=20.0)
    assert shares == pytest.approx(50.0)
    assert avg == pytest.approx(0.40)
    assert fee == 0.0


def test_buy_walks_multiple_levels():
    asks = [(0.40, 10.0), (0.45, 100.0)]
    # First level: 10 shares * 0.40 = 4. Remaining budget 6 at 0.45 -> 13.333 shares.
    shares, avg, fee = fill_market_buy(asks, budget_usdc=10.0)
    assert shares == pytest.approx(10.0 + 6.0 / 0.45)
    expected_avg = (10.0 * 0.40 + 6.0) / shares
    assert avg == pytest.approx(expected_avg)


def test_buy_with_empty_book():
    shares, avg, fee = fill_market_buy([], budget_usdc=100.0)
    assert shares == 0.0 and avg == 0.0 and fee == 0.0


def test_buy_with_fee_reserves_for_fee():
    asks = [(1.00, 1000.0)]  # easy math: every dollar buys 1 share
    shares, avg, fee = fill_market_buy(asks, budget_usdc=100.0, fee_bps=100.0)  # 1%
    # We must have shares*avg + fee <= 100 with fee = 1% of notional.
    notional = shares * avg
    assert notional + fee == pytest.approx(100.0, rel=1e-9)
    assert fee == pytest.approx(notional * 0.01)


def test_sell_walks_descending_bids():
    bids = [(0.50, 10.0), (0.49, 100.0)]
    shares, avg, fee = fill_market_sell(bids, target_shares=30.0)
    assert shares == pytest.approx(30.0)
    expected_avg = (10 * 0.50 + 20 * 0.49) / 30
    assert avg == pytest.approx(expected_avg)


def test_sell_runs_out_of_depth():
    bids = [(0.50, 5.0)]
    shares, avg, fee = fill_market_sell(bids, target_shares=20.0)
    assert shares == pytest.approx(5.0)
    assert avg == pytest.approx(0.50)


# ---------- Ledger state machine -------------------------------------------

ASKS = [(0.40, 100.0), (0.45, 100.0)]
BIDS = [(0.55, 100.0), (0.50, 100.0)]


def test_buy_creates_position_and_decrements_cash():
    led = Ledger(cash=100.0, starting_cash=100.0)
    fill = led.buy("eth-3500", "Yes", "tok-yes", 20.0, ASKS)
    assert fill.shares == pytest.approx(50.0)
    assert led.cash == pytest.approx(80.0)
    pos = led.positions["eth-3500::Yes"]
    assert pos.shares == pytest.approx(50.0)
    assert pos.avg_cost == pytest.approx(0.40)


def test_buy_averages_into_existing_position():
    led = Ledger(cash=200.0, starting_cash=200.0)
    led.buy("eth", "Yes", "t1", 20.0, [(0.40, 50.0)])      # 50 shares @ 0.40
    led.buy("eth", "Yes", "t1", 20.0, [(0.50, 50.0)])      # 40 shares @ 0.50
    pos = led.positions["eth::Yes"]
    expected_shares = 50 + 40
    expected_avg = (50 * 0.40 + 40 * 0.50) / expected_shares
    assert pos.shares == pytest.approx(expected_shares)
    assert pos.avg_cost == pytest.approx(expected_avg)


def test_buy_rejects_insufficient_cash():
    led = Ledger(cash=10.0, starting_cash=10.0)
    with pytest.raises(ValueError, match="insufficient cash"):
        led.buy("eth", "Yes", "t1", 20.0, ASKS)


def test_sell_realizes_pnl():
    led = Ledger(cash=100.0, starting_cash=100.0)
    led.buy("eth", "Yes", "t1", 20.0, ASKS)                # 50 sh @ 0.40, cash 80
    fill = led.sell("eth", "Yes", 50.0, BIDS)              # all 50 sh @ 0.55
    assert fill.shares == pytest.approx(50.0)
    assert led.cash == pytest.approx(80.0 + 50 * 0.55)
    # Realized = proceeds - cost basis = 27.5 - 20.0 = 7.5
    assert led.realized_pnl == pytest.approx(7.5)
    assert "eth::Yes" not in led.positions


def test_sell_rejects_oversize():
    led = Ledger(cash=100.0, starting_cash=100.0)
    led.buy("eth", "Yes", "t1", 20.0, ASKS)
    with pytest.raises(ValueError, match="cannot sell"):
        led.sell("eth", "Yes", 1000.0, BIDS)


def test_settle_pays_winners_zeros_losers():
    led = Ledger(cash=100.0, starting_cash=100.0)
    led.buy("eth", "Yes", "t1", 20.0, [(0.40, 100.0)])     # 50 sh Yes @ 0.40
    led.buy("eth", "No",  "t2", 20.0, [(0.50, 100.0)])     # 40 sh No @ 0.50
    summary = led.settle("eth", "Yes")
    assert summary["settled_positions"] == 2
    assert summary["payout"] == pytest.approx(50.0)        # 50 winning shares * $1
    # Realized pnl from settle: (50 - 20) + (0 - 20) = 10.0
    assert summary["realized_pnl"] == pytest.approx(10.0)
    assert led.cash == pytest.approx(100.0 - 40 + 50)      # started 100, spent 40, paid 50
    assert led.positions == {}


def test_mark_computes_unrealized_and_equity():
    led = Ledger(cash=100.0, starting_cash=100.0)
    led.buy("eth", "Yes", "t1", 20.0, [(0.40, 100.0)])     # 50 sh @ 0.40, cash 80
    snapshot = led.mark({("eth", "Yes"): 0.55})
    assert snapshot["cash"] == pytest.approx(80.0)
    pos = snapshot["positions"][0]
    assert pos["mtm_value"] == pytest.approx(50 * 0.55)
    assert pos["unrealized_pnl"] == pytest.approx(50 * 0.55 - 50 * 0.40)
    assert snapshot["equity"] == pytest.approx(80.0 + 27.5)
    assert snapshot["total_pnl"] == pytest.approx(27.5 - 20.0)


def test_persistence_round_trip(tmp_path: Path):
    state = tmp_path / "paper.json"
    trades = tmp_path / "trades.jsonl"
    led = Ledger(cash=100.0, starting_cash=100.0, fee_bps=50.0)
    led.buy("eth", "Yes", "t1", 20.0, [(0.40, 100.0)])
    pre_save_shares = led.positions["eth::Yes"].shares
    pre_save_cash = led.cash
    save(led, state, trades)
    # After save, fills are flushed to disk.
    assert led.fills == []
    assert trades.exists() and trades.stat().st_size > 0

    loaded = load(state)
    assert loaded.cash == pytest.approx(pre_save_cash)
    assert loaded.starting_cash == 100.0
    assert loaded.fee_bps == 50.0
    assert "eth::Yes" in loaded.positions
    assert loaded.positions["eth::Yes"].shares == pytest.approx(pre_save_shares)


def test_load_missing_state_returns_default(tmp_path: Path):
    led = load(tmp_path / "nonexistent.json")
    assert led.cash == pytest.approx(1000.0)
    assert led.positions == {}


def test_partial_sell_keeps_position():
    led = Ledger(cash=200.0, starting_cash=200.0)
    led.buy("eth", "Yes", "t1", 40.0, [(0.40, 200.0)])     # 100 shares
    led.sell("eth", "Yes", 30.0, [(0.50, 200.0)])
    pos = led.positions.get("eth::Yes")
    assert pos is not None
    assert pos.shares == pytest.approx(70.0)
    # avg cost basis unchanged on partial sell
    assert pos.avg_cost == pytest.approx(0.40)


def test_trade_log_is_jsonl(tmp_path: Path):
    state = tmp_path / "paper.json"
    trades = tmp_path / "trades.jsonl"
    led = Ledger(cash=100.0, starting_cash=100.0)
    led.buy("eth", "Yes", "t1", 10.0, [(0.40, 100.0)])
    led.buy("eth", "Yes", "t1", 10.0, [(0.40, 100.0)])
    save(led, state, trades)
    lines = trades.read_text().strip().split("\n")
    assert len(lines) == 2
    parsed = [json.loads(l) for l in lines]
    assert all(p["side"] == "buy" for p in parsed)
    assert all(p["market_slug"] == "eth" for p in parsed)
