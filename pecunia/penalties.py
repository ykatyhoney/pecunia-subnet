"""Penalties under contract-v2: what a miner loses, and for what, in one place.

There are four layers, from one document up to the pay:

  document   An answer that is not JSON, is cut off by the token or time limit, invents a value the document
             does not print, adds or drops a line, or wraps itself in a code fence loses points on that
             document (scoring.py). An invented value costs as much as a missing one.
  round      A package that breaks the contract, does not match its commitment, or was not public when the
             repos were read has no score in that round (the validator). Validators keep a copy of every package
             from the moment they read it, so taking a repo down after seeing the exam changes nothing.
  hotkey     Faults that waste every validator's work, or that cannot be accidents, are strikes (below).
             contract.strikes_for_cooldown strikes inside contract.strike_rounds rounds start a cooldown:
             for contract.cooldown_rounds rounds the hotkey's new packages are not evaluated. Records it
             already holds are not touched.
  pay        A copy of another hotkey's weights is never paid, and a package that is not proven better than
             the front it meets is paid nothing (weights.py).

Faults that may not be the miner's doing are never strikes: a Hugging Face outage, a problem on the
validator's machine or in its engine after the adapter was loaded, a repo that is simply published late
(it waits a round), an honest but weak adapter.
"""
from __future__ import annotations

# Strike reasons.
PACKAGE = "package"      # the files break the contract, or are not the ones the commitment names
REJECTED = "rejected"    # the engine could not load the adapter
RUNAWAY = "runaway"      # too many documents were cut off by the token or time limit
# The first two are faults of the commitment itself: it earns the strike once and is out until it is replaced.
# A runaway package is struck in every round it runs away in.
PERMANENT = (PACKAGE, REJECTED)

EXPLAINED = {
    PACKAGE: "the package breaks the contract or does not match its commitment",
    REJECTED: "the inference engine could not load the adapter",
    RUNAWAY: "too many answers were cut off by the token or time limit",
}


def strike(strikes: dict, cooldowns: dict, hotkey: str, round_index: int, reason: str, contract) -> int | None:
    """Note a strike against the hotkey in this round. Returns the round its packages are evaluated again from
    if this strike started (or extended) a cooldown, else None.

    strikes: hotkey -> [[round, reason], ...]; cooldowns: hotkey -> the first round after the cooldown. Both are
    plain dicts so they can live in the validator's state file. A reason counts once per round.
    """
    recent = [s for s in strikes.get(hotkey, []) if s[0] > round_index - contract.strike_rounds]
    if [round_index, reason] not in recent:
        recent.append([round_index, reason])
    strikes[hotkey] = recent
    if len(recent) >= contract.strikes_for_cooldown and contract.cooldown_rounds > 0:
        until = round_index + 1 + contract.cooldown_rounds
        if cooldowns.get(hotkey, 0) < until:
            cooldowns[hotkey] = until
            return until
    return None


def cooling(cooldowns: dict, hotkey: str, round_index: int) -> bool:
    """Whether the hotkey sits this round out."""
    return cooldowns.get(hotkey, 0) > round_index


def forget(strikes: dict, cooldowns: dict, round_index: int, contract) -> None:
    """Drop strikes that have left the window and cooldowns that are over."""
    for hotkey in list(strikes):
        kept = [s for s in strikes[hotkey] if s[0] > round_index - contract.strike_rounds]
        if kept:
            strikes[hotkey] = kept
        else:
            del strikes[hotkey]
    for hotkey in [h for h, until in cooldowns.items() if until <= round_index]:
        del cooldowns[hotkey]


def runaway(cut_off: int, documents: int, contract) -> bool:
    """Whether so many of a package's answers were cut off that it counts as abuse of the validators' time."""
    return documents > 0 and cut_off / documents > contract.runaway_share
