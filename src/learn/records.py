"""Prediction records: what the swarm said, waiting to be scored.

Every autopilot round that produces votes appends one PredictionRecord
with the YES mid at decision time. A later round resolves records whose
horizon has passed by comparing against the current YES mid and emitting
one score event per vote (plus one for the arbitrator's final call).

If the book has no mid when a record comes due (thin or closed market),
the record stays pending and is retried next round; after
STALE_FACTOR * horizon it is dropped as unresolvable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.learn.tracker import score_action

STALE_FACTOR = 4.0


@dataclass
class PredictionRecord:
    ts: float                  # decision time (unix seconds)
    resolve_after_sec: float   # horizon before scoring
    yes_outcome: str
    yes_mid: float             # YES mid at decision time
    eth_mid: float | None      # informational only
    votes: list[dict] = field(default_factory=list)   # {role, action, confidence}
    final: dict | None = None                          # arbitrator's call

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PredictionRecord":
        return cls(
            ts=float(d["ts"]),
            resolve_after_sec=float(d["resolve_after_sec"]),
            yes_outcome=str(d["yes_outcome"]),
            yes_mid=float(d["yes_mid"]),
            eth_mid=d.get("eth_mid"),
            votes=list(d.get("votes", [])),
            final=d.get("final"),
        )


# ---------- pending-store I/O -------------------------------------------------

def load_pending(path: Path) -> list[PredictionRecord]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text())
    return [PredictionRecord.from_dict(d) for d in raw.get("records", [])]


def save_pending(path: Path, records: list[PredictionRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"records": [r.to_dict() for r in records]}, indent=2))


# ---------- resolution ----------------------------------------------------------

def resolve_due(
    records: list[PredictionRecord],
    now: float,
    yes_mid_now: float | None,
    stale_factor: float = STALE_FACTOR,
) -> tuple[list[PredictionRecord], list[dict], list[PredictionRecord]]:
    """Split records into (still_pending, score_events, dropped_stale).

    A record is due once now - ts >= resolve_after_sec. Due records are
    scored against yes_mid_now when available; with no mid they stay
    pending until stale_factor * horizon, then get dropped. Each scored
    record yields one event per role vote plus one for the arbitrator.
    """
    pending: list[PredictionRecord] = []
    events: list[dict] = []
    dropped: list[PredictionRecord] = []

    for record in records:
        age = now - record.ts
        if age < record.resolve_after_sec:
            pending.append(record)
            continue
        if yes_mid_now is None:
            if age >= stale_factor * record.resolve_after_sec:
                dropped.append(record)
            else:
                pending.append(record)
            continue

        delta = yes_mid_now - record.yes_mid
        scored = list(record.votes)
        if record.final is not None:
            scored.append(record.final)
        for vote in scored:
            events.append({
                "decided_ts": record.ts,
                "resolved_ts": now,
                "role": vote["role"],
                "action": vote["action"],
                "confidence": vote["confidence"],
                "yes_mid_then": record.yes_mid,
                "yes_mid_now": yes_mid_now,
                "delta": delta,
                "score": score_action(vote["action"], vote["confidence"], delta),
            })

    return pending, events, dropped
