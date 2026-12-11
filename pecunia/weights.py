"""From round scores to on-chain weights, under contract-v1.1.

1. Records: a submission is a record if its final score beats the base model's and every earlier
   submission's by more than the margin. "Earlier" includes unpaid competitors, such as copies of
   someone else's weights. A copy, even with its weights nudged so the hash differs, has to beat
   the original by the margin, which a mere copy almost never does.
2. Each paid record is paid for the improvement it brought: its score minus the best score before
   it (the base model's, for the first record). The improvements add up to the best score minus
   the base model's, so splitting one model into a staircase of weaker versions from several
   hotkeys earns nothing extra. Unpaid records raise the bar but are paid to no one.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    uid: int | None  # None for an unpaid competitor
    hotkey: str
    block: int       # first block at which the submission was committed
    score: float     # final score in this round


def records(entries: list[Entry], base_score: float, margin: float) -> list[tuple[Entry, float]]:
    """(record, improvement) for every record, paid or not, in commitment order."""
    found, best = [], base_score
    for e in sorted(entries, key=lambda e: (e.block, e.hotkey)):
        if e.score > best + margin:
            found.append((e, e.score - best))
        best = max(best, e.score)
    return found


def weights(entries: list[Entry], base_score: float, margin: float) -> dict[int, float]:
    """uid -> weight in proportion to each paid record's improvement, summing to 1; empty without one."""
    raw = {}
    for e, improvement in records(entries, base_score, margin):
        if e.uid is not None:
            raw[e.uid] = raw.get(e.uid, 0.0) + improvement
    total = sum(raw.values())
    return {uid: w / total for uid, w in raw.items()} if total > 0 else {}
