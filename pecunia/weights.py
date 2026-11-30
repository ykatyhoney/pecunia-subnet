"""From round scores to on-chain weights.

contract-v1 (records, weights) comes first; weights-v2 for contract-v2 (rank, payout) follows it.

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

import math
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


# ---------------------------------------------------------------------------------------------------------------
# weights-v2 (contract-v2, docs/rounds.md §5). Same order, same idea (a package is paid for what it adds), but
# a record now has to be proven on evidence pooled over several rounds, is credited for the share of the
# remaining error it removed, and counts less as it ages.
# ---------------------------------------------------------------------------------------------------------------

SCORE_CAP = 0.99  # mean scores are capped here before the error ratio is taken, so a credit stays finite


@dataclass(frozen=True)
class Ranked:
    mark: str          # "hotkey|package": the name the ledger and the reports use for this submission
    hotkey: str
    package: str       # scores are kept per package: a copy has the scores of its original
    block: int         # first block at which the hotkey committed the package
    uid: int | None    # None: not paid (a copy of someone else's weights, or a hotkey that is gone)


@dataclass(frozen=True)
class Verdict:
    entry: Ranked
    front: str             # the package it was compared with: the best one committed before it
    documents: int         # documents both were scored on in the evidence rounds
    delta: float | None    # its mean score minus the front's on those documents; None without shared documents
    error: float | None    # standard error of delta
    record: bool
    credit: float          # ln of the front's remaining error over its own; 0 unless it is a record


def evidence(later: str, earlier: str, history: list[dict]):
    """Compare two packages on every document both were scored on, over the given rounds.

    history: one {"weights": {document: weight}, "scores": {package: {document: score}}, "groups": {document:
    invoice}} per round; "groups" may be missing. Returns (documents, delta, standard error, later's mean,
    earlier's mean), the last four None without shared documents. The means are weighted by the exams' document
    weights. The standard error is that of a weighted mean over invoices, not documents: the captures of one
    invoice (its PDF, a scan, a photo) rise and fall together, so they are one piece of evidence, not three.
    """
    clusters: dict = {}  # (round, invoice) -> [weight, weighted sum of later's scores, of earlier's scores]
    documents = 0
    for index, rnd in enumerate(history):
        a, b = rnd["scores"].get(later), rnd["scores"].get(earlier)
        if not a or not b:
            continue
        groups = rnd.get("groups") or {}
        for d in a:
            weight = rnd["weights"].get(d, 0)
            if d in b and weight > 0:
                cluster = clusters.setdefault((index, groups.get(d, d)), [0.0, 0.0, 0.0])
                cluster[0] += weight
                cluster[1] += weight * a[d]
                cluster[2] += weight * b[d]
                documents += 1
    total = sum(c[0] for c in clusters.values())
    if not clusters or total <= 0:
        return 0, None, None, None, None
    mean_later = sum(c[1] for c in clusters.values()) / total
    mean_earlier = sum(c[2] for c in clusters.values()) / total
    delta, n = mean_later - mean_earlier, len(clusters)
    if n < 2:
        return documents, delta, math.inf, mean_later, mean_earlier
    spread = sum((c[1] - c[2] - c[0] * delta) ** 2 for c in clusters.values()) / total ** 2
    return documents, delta, math.sqrt(spread * n / (n - 1)), mean_later, mean_earlier


def rank(entries: list[Ranked], baseline: str, history: list[dict], contract, standing=frozenset()) -> list[Verdict]:
    """Judge every submission against the front it meets, walking in commitment order.

    The front starts as `baseline` (the package key of the season's reference). A submission is a record when
    its gain over the front is above contract.record_margin at contract.record_confidence standard errors, on at
    least contract.qualifier_documents shared documents; one whose mark is in `standing` (it was a record in the
    ranking before this one) stays one while its gain stays above zero. Any submission that scores above the
    front becomes the new front, record or not, paid or not, so a copy or a lucky near-equal raises the bar
    instead of sharing the prize. Give it only submissions that have scores in the latest round: one that was
    not evaluated would stand in the way of everything after it as a front nobody can be compared with.
    """
    verdicts, front = [], baseline
    for entry in sorted(entries, key=lambda e: (e.block, e.hotkey)):
        documents, delta, error, own, fronts = evidence(entry.package, front, history)
        proven = (delta is not None and documents >= contract.qualifier_documents
                  and delta - contract.record_confidence * error > contract.record_margin)
        record = proven or (entry.mark in standing and delta is not None and delta > 0)
        credit = math.log((1 - min(fronts, SCORE_CAP)) / (1 - min(own, SCORE_CAP))) if record else 0.0
        verdicts.append(Verdict(entry, front, documents, delta, error, record and credit > 0, max(credit, 0.0)))
        if delta is not None and delta > 0:
            front = entry.package
    return verdicts


def freshness(age: int, contract) -> float:
    """How much a credit counts `age` rounds after it was first earned: 1, halving every credit_half_life rounds,
    never below credit_floor."""
    return max(contract.credit_floor, 0.5 ** (max(age, 0) / contract.credit_half_life))


def payout(records: list[tuple[int | None, float, int]], contract) -> tuple[dict[int, float], float]:
    """(uid -> weight, burned share) for (uid, credit, age in rounds) records.

    Paid records (uid not None) share the miner weight in proportion to credit x freshness. With
    contract.burn_unearned they share only min(1, sum / contract.full_payout_credit) of it and the rest is
    burned; without it they share everything. With no paid record everything is burned.
    """
    raw: dict[int, float] = {}
    for uid, credit, age in records:
        if uid is not None and credit > 0:
            raw[uid] = raw.get(uid, 0.0) + credit * freshness(age, contract)
    total = sum(raw.values())
    if total <= 0:
        return {}, 1.0
    share = min(1.0, total / contract.full_payout_credit) if contract.burn_unearned else 1.0
    return {uid: share * value / total for uid, value in raw.items()}, 1.0 - share
