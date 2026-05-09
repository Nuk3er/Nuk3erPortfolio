"""Phase 4: paper-fill ledger.

Pure-Python state machine that simulates Polymarket fills by walking the
book. No real orders, no signed transactions, no wallet. State persists
to a JSON file plus a JSONL trade log.

Design choices:
  * Long-only. You can only sell shares you already own.
  * Market orders only. Limit orders are out of scope.
  * Fees default to 0% but configurable per-Ledger.
  * Fills are deterministic given a (book, budget) pair, so tests can
    assert exact fill prices.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

DEFAULT_STARTING_USDC = 1_000.0


# ---------- data shapes -----------------------------------------------------

@dataclass
class Position:
    market_slug: str
    outcome: str
    token_id: str
    shares: float
    avg_cost: float  # USDC per share, fee-inclusive

    def cost_basis(self) -> float:
        return self.shares * self.avg_cost


@dataclass
class Fill:
    ts: float
    market_slug: str
    outcome: str
    token_id: str
    side: str             # "buy" or "sell"
    shares: float
    avg_price: float      # USDC per share, pre-fee
    notional: float       # shares * avg_price
    fee: float            # USDC paid in fees
    cash_delta: float     # signed change to cash (negative for buys)


# ---------- pure book walker ------------------------------------------------

def _walk_levels(
    levels: Iterable[tuple[float, float]],
    *,
    budget_usdc: float | None = None,
    target_shares: float | None = None,
) -> tuple[float, float, float]:
    """Walk price levels filling either a USDC budget or a share target.

    Levels must already be sorted in execution order (best price first).
    Returns (filled_shares, total_notional, levels_consumed).
    Exactly one of budget_usdc or target_shares must be provided.
    """
    if (budget_usdc is None) == (target_shares is None):
        raise ValueError("provide exactly one of budget_usdc, target_shares")

    filled = 0.0
    notional = 0.0
    consumed = 0

    for price, size in levels:
        if price <= 0 or size <= 0:
            continue
        if budget_usdc is not None:
            remaining_usdc = budget_usdc - notional
            if remaining_usdc <= 0:
                break
            shares_at_level = min(size, remaining_usdc / price)
        else:
            assert target_shares is not None
            remaining_shares = target_shares - filled
            if remaining_shares <= 0:
                break
            shares_at_level = min(size, remaining_shares)
        if shares_at_level <= 0:
            break
        filled += shares_at_level
        notional += shares_at_level * price
        consumed += 1

    return filled, notional, consumed


def fill_market_buy(
    asks: list[tuple[float, float]],
    budget_usdc: float,
    fee_bps: float = 0.0,
) -> tuple[float, float, float]:
    """Simulate a market buy walking ascending asks.

    Returns (shares_filled, avg_price_pre_fee, fee_usdc).
    fee_bps is applied to notional (1 bp = 0.0001).
    """
    if budget_usdc <= 0:
        return 0.0, 0.0, 0.0
    fee_factor = fee_bps / 10_000.0
    # Reserve fee out of budget so fee + notional fit inside budget_usdc.
    available_for_notional = budget_usdc / (1.0 + fee_factor)
    shares, notional, _ = _walk_levels(asks, budget_usdc=available_for_notional)
    if shares <= 0:
        return 0.0, 0.0, 0.0
    avg_price = notional / shares
    fee = notional * fee_factor
    return shares, avg_price, fee


def fill_market_sell(
    bids: list[tuple[float, float]],
    target_shares: float,
    fee_bps: float = 0.0,
) -> tuple[float, float, float]:
    """Simulate a market sell walking descending bids.

    Returns (shares_filled, avg_price_pre_fee, fee_usdc).
    """
    if target_shares <= 0:
        return 0.0, 0.0, 0.0
    shares, notional, _ = _walk_levels(bids, target_shares=target_shares)
    if shares <= 0:
        return 0.0, 0.0, 0.0
    avg_price = notional / shares
    fee = notional * (fee_bps / 10_000.0)
    return shares, avg_price, fee


# ---------- ledger ----------------------------------------------------------

def _pos_key(slug: str, outcome: str) -> str:
    return f"{slug}::{outcome}"


@dataclass
class Ledger:
    """Mutable paper-trading state. Persist via :meth:`to_dict` / :meth:`from_dict`."""

    cash: float = DEFAULT_STARTING_USDC
    starting_cash: float = DEFAULT_STARTING_USDC
    realized_pnl: float = 0.0
    fee_bps: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)

    # ---- buys --------------------------------------------------------------

    def buy(
        self,
        market_slug: str,
        outcome: str,
        token_id: str,
        usdc_amount: float,
        asks: list[tuple[float, float]],
        ts: float | None = None,
    ) -> Fill:
        if usdc_amount <= 0:
            raise ValueError(f"usdc_amount must be > 0, got {usdc_amount}")
        if usdc_amount > self.cash + 1e-9:
            raise ValueError(
                f"insufficient cash: requested {usdc_amount}, have {self.cash}"
            )
        shares, avg_price, fee = fill_market_buy(asks, usdc_amount, self.fee_bps)
        if shares <= 0:
            raise RuntimeError("no fillable depth on the ask side")
        notional = shares * avg_price
        cost = notional + fee
        # Cash actually leaving wallet: cost. Anything left over from the
        # budget stays as cash (we held it back when sizing).
        self.cash -= cost
        key = _pos_key(market_slug, outcome)
        if key in self.positions:
            pos = self.positions[key]
            new_shares = pos.shares + shares
            new_avg = (pos.cost_basis() + cost) / new_shares
            pos.shares = new_shares
            pos.avg_cost = new_avg
        else:
            self.positions[key] = Position(
                market_slug=market_slug, outcome=outcome, token_id=token_id,
                shares=shares, avg_cost=cost / shares,
            )
        fill = Fill(
            ts=ts if ts is not None else time.time(),
            market_slug=market_slug, outcome=outcome, token_id=token_id,
            side="buy", shares=shares, avg_price=avg_price,
            notional=notional, fee=fee, cash_delta=-cost,
        )
        self.fills.append(fill)
        return fill

    # ---- sells -------------------------------------------------------------

    def sell(
        self,
        market_slug: str,
        outcome: str,
        shares: float,
        bids: list[tuple[float, float]],
        ts: float | None = None,
    ) -> Fill:
        if shares <= 0:
            raise ValueError(f"shares must be > 0, got {shares}")
        key = _pos_key(market_slug, outcome)
        pos = self.positions.get(key)
        if pos is None or pos.shares < shares - 1e-9:
            held = pos.shares if pos else 0.0
            raise ValueError(
                f"cannot sell {shares} of {market_slug}/{outcome}: hold {held}"
            )
        filled, avg_price, fee = fill_market_sell(bids, shares, self.fee_bps)
        if filled <= 0:
            raise RuntimeError("no fillable depth on the bid side")
        notional = filled * avg_price
        proceeds = notional - fee
        self.cash += proceeds
        # Realized P&L = proceeds - cost basis of shares sold
        self.realized_pnl += proceeds - filled * pos.avg_cost
        pos.shares -= filled
        if pos.shares <= 1e-9:
            self.positions.pop(key)
        fill = Fill(
            ts=ts if ts is not None else time.time(),
            market_slug=market_slug, outcome=pos.outcome, token_id=pos.token_id,
            side="sell", shares=filled, avg_price=avg_price,
            notional=notional, fee=fee, cash_delta=proceeds,
        )
        self.fills.append(fill)
        return fill

    # ---- settle ------------------------------------------------------------

    def settle(self, market_slug: str, winning_outcome: str) -> dict[str, float]:
        """Resolve all positions on a market.

        Winning-outcome shares pay 1 USDC each; losing positions go to zero.
        Returns a summary of payouts and realized P&L per position.
        """
        keys = [k for k, p in self.positions.items() if p.market_slug == market_slug]
        if not keys:
            return {"settled_positions": 0, "payout": 0.0, "realized_pnl": 0.0}
        total_payout = 0.0
        total_realized = 0.0
        for key in keys:
            pos = self.positions.pop(key)
            payout = pos.shares if pos.outcome == winning_outcome else 0.0
            total_payout += payout
            total_realized += payout - pos.cost_basis()
        self.cash += total_payout
        self.realized_pnl += total_realized
        return {
            "settled_positions": len(keys),
            "payout": total_payout,
            "realized_pnl": total_realized,
        }

    # ---- mark-to-market ----------------------------------------------------

    def mark(self, mids: dict[tuple[str, str], float]) -> dict[str, Any]:
        """Mark positions to provided mids (keyed by (slug, outcome))."""
        positions_mtm = []
        unrealized = 0.0
        for key, pos in self.positions.items():
            mid = mids.get((pos.market_slug, pos.outcome))
            if mid is None:
                positions_mtm.append({**asdict(pos), "mid": None, "unrealized": None})
                continue
            mtm_value = pos.shares * mid
            unrealized_pos = mtm_value - pos.cost_basis()
            unrealized += unrealized_pos
            positions_mtm.append({
                **asdict(pos),
                "mid": mid,
                "mtm_value": mtm_value,
                "unrealized_pnl": unrealized_pos,
            })
        equity = self.cash + sum(
            p.get("mtm_value") or 0.0 for p in positions_mtm
        )
        return {
            "cash": self.cash,
            "starting_cash": self.starting_cash,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": unrealized,
            "equity": equity,
            "total_pnl": equity - self.starting_cash,
            "positions": positions_mtm,
        }

    # ---- persistence -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "cash": self.cash,
            "starting_cash": self.starting_cash,
            "realized_pnl": self.realized_pnl,
            "fee_bps": self.fee_bps,
            "positions": {k: asdict(v) for k, v in self.positions.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Ledger":
        ledger = cls(
            cash=d["cash"],
            starting_cash=d.get("starting_cash", d["cash"]),
            realized_pnl=d.get("realized_pnl", 0.0),
            fee_bps=d.get("fee_bps", 0.0),
        )
        for key, raw in d.get("positions", {}).items():
            ledger.positions[key] = Position(**raw)
        return ledger


# ---------- I/O helpers -----------------------------------------------------

def save(ledger: Ledger, state_path: Path, trades_path: Path | None = None) -> None:
    """Persist ledger snapshot. If trades_path is provided, append new fills as JSONL.

    The fills list is intentionally NOT stored in state.json -- it grows
    unboundedly. Use trades_path for the append-only audit log.
    """
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(ledger.to_dict(), indent=2))
    if trades_path is not None and ledger.fills:
        trades_path.parent.mkdir(parents=True, exist_ok=True)
        with trades_path.open("a") as f:
            for fill in ledger.fills:
                f.write(json.dumps(asdict(fill)) + "\n")
        ledger.fills.clear()


def load(state_path: Path) -> Ledger:
    if not state_path.exists():
        return Ledger()
    return Ledger.from_dict(json.loads(state_path.read_text()))
