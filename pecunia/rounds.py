"""The clock of contract-v2: when each round's submissions close, its exam opens, and its weights are due.

Rounds follow time, not blocks, because the exam opens by a time lock. All times are unix seconds as the
chain's own block timestamps give them, so every validator reads the same clock.

    deadline          opens              report                  settle
    ───┬───────────────┬──────────────────┬───────────────────────┬──────────►
       commitments     the exam can be    report hashes must be   validators switch to
       after this      read; evaluation   on chain; reports are   the round's weights
       wait a round    begins             published from here
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class Round:
    index: int      # which round: the exam opens at index x round_seconds + round_offset_seconds
    deadline: int   # the last moment a commitment can be made for this round
    opens: int      # the exam opens
    report: int     # report hashes are due; reports are published from here
    settle: int     # the round's weights take over


def at(contract, index: int) -> Round:
    opens = index * contract.round_seconds + contract.round_offset_seconds
    return Round(index, opens - contract.deadline_seconds, opens, opens + contract.report_seconds,
                 opens + contract.settle_seconds)


def of(contract, now: float) -> Round:
    """The latest round whose exam has opened at `now`."""
    return at(contract, int((now - contract.round_offset_seconds) // contract.round_seconds))


def upcoming(contract, now: float) -> Round:
    """The round a commitment made at `now` takes part in: the first whose deadline has not passed."""
    current = of(contract, now)
    following = at(contract, current.index + 1)
    return following if now <= following.deadline else at(contract, current.index + 2)


def utc(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
