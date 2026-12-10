"""The weekly competition of contract-v1.2: when a week runs, which paid submissions count, the week's documents,
and what a settled week pays.

A week runs from Tuesday 00:00 UTC to the next, on the chain's block timestamps: round_seconds 604,800 from
round_offset_seconds 432,000 (unix time 0 was a Thursday). Each paid commitment on the contract's channel is one
pack. A hotkey may submit submissions_per_day packs per UTC day, counted in chain order; later ones are refused,
and what they paid is not refunded.

Every pack is scored on the week's exam: documents_per_tier documents of each exam tier, drawn by the validator from
the original documents of the exam country in its pool. A pack's score is the mean of its documents' scores. A
hotkey's best pack of the week is also scored on the week's confirmation documents, as many again and none of the
exam's, whose scores nobody is shown before the week settles: picking the best of many tries favours a lucky one,
and the confirmation is what the hotkey is paid on.

    Tue 00:00                                       Tue 00:00              Tue 12:00
    ───┬─────────────────────────────────────────────┬──────────────────────┬──────────────────►
       week w: packs paid in it are scored on         week w closes; what    week w settles: its shares
       week w's exam as they come, first in first     it queued is scored    hold until week w+1 settles
       out, and each hotkey's best is confirmed
"""
from __future__ import annotations

import random

DAY_SECONDS = 86400
SAME_ANSWERS = 5  # documents that must tell two packs apart before identical answers on all of them make a copy


def week_of(contract, t: float) -> int:
    """The week a time falls in."""
    return int((t - contract.round_offset_seconds) // contract.round_seconds)


def week_start(contract, week: int) -> int:
    return week * contract.round_seconds + contract.round_offset_seconds


def settle_time(contract, week: int) -> int:
    """When the shares of `week` are due: settle_seconds after it closes."""
    return week_start(contract, week + 1) + contract.settle_seconds


def day_of(t: float) -> int:
    """The UTC day a time falls in, counted from 1970-01-01."""
    return int(t // DAY_SECONDS)


def tier_of(entry: dict) -> int | None:
    """The difficulty tier of a manifest entry ("tier07" is 7), or None."""
    label = entry.get("difficulty")
    if isinstance(label, str) and label.startswith("tier") and label[4:].isdigit():
        return int(label[4:])
    return None


def eligible(contract, entry: dict) -> bool:
    """Whether a pool document may be drawn: an original (no capture of another document), of the exam country, in
    one of the exam tiers."""
    return (entry.get("country") == contract.exam_country and not entry.get("parent_document_id")
            and not entry.get("augmentation") and tier_of(entry) in contract.exam_tiers)


def draw(contract, pool: list, netuid: int, week: int, salt: str = "") -> tuple[list, list]:
    """The week's exam and confirmation documents: documents_per_tier of each exam tier for each, never the same
    document in both, in tier order. The same pool, subnet, week and `salt` always give the same documents; the
    validator's salt is the hash of the last block before the week begins, so nobody knows them before. Raises
    ValueError when the pool has too few eligible documents in a tier."""
    by_tier: dict[int, list] = {tier: [] for tier in contract.exam_tiers}
    for document in pool:
        if eligible(contract, document.entry):
            by_tier[tier_of(document.entry)].append(document)
    exam, confirm, short = [], [], []
    count = contract.documents_per_tier
    for tier in contract.exam_tiers:
        found = sorted(by_tier[tier], key=lambda d: d.id)
        if len(found) < 2 * count:
            short.append(f"tier {tier} has {len(found)}")
            continue
        random.Random(f"{contract.version}:{netuid}:{week}:{salt}:{tier}").shuffle(found)
        exam += found[:count]
        confirm += found[count:2 * count]
    if short:
        raise ValueError(f"the pool has too few original {contract.exam_country} documents for a week: "
                         f"{', '.join(short)}, and {2 * count} a tier are needed")
    return exam, confirm


def check_documents(contract, documents: list) -> None:
    """Refuse documents that are not an exam of the contract: each eligible, and documents_per_tier of each tier."""
    tiers = [tier_of(d.entry) for d in documents]
    if (not all(eligible(contract, d.entry) for d in documents)
            or sorted(tiers) != sorted(t for t in contract.exam_tiers for _ in range(contract.documents_per_tier))):
        raise ValueError(f"not an exam of {contract.version}: it must hold {contract.documents_per_tier} original "
                         f"{contract.exam_country} documents of each of tiers {contract.exam_tiers}")


def mean_score(documents: list[dict]) -> float:
    """A pack's score: the mean of its documents' scores."""
    return sum(d["score"] for d in documents) / len(documents) if documents else 0.0


def same_answers(pack: list[dict], earlier: list[dict], base: list[dict], least: int = SAME_ANSWERS) -> bool:
    """Whether `pack` answered exactly as `earlier` did wherever the two could differ: on every document where one
    of them is wrong, unless both gave the base model's answer there, and on at least `least` such documents.

    Each is a list of documents, {"id", "answer" (a digest; None for no answer), "right"}. Two packs trained apart
    differ somewhere among their mistakes; a pack that repeats another's mistakes one for one behaves as that pack
    does, whatever its weights look like."""
    theirs = {d["id"]: d for d in earlier}
    plain = {d["id"]: d["answer"] for d in base}
    telling = 0
    for mine in pack:
        other = theirs.get(mine["id"])
        if other is None or mine["answer"] is None or other["answer"] is None or (mine["right"] and other["right"]):
            continue
        if mine["answer"] == other["answer"] == plain.get(mine["id"]):
            continue  # a mistake of the base model that both kept tells nothing
        if mine["answer"] != other["answer"]:
            return False
        telling += 1
    return telling >= least


def shares(contract, confirmed: dict[str, float], base: float) -> dict[str, float]:
    """hotkey -> its share of the week's pay, from each hotkey's confirmed score and the base model's score on the
    same documents. Only hotkeys whose score beats the base model's by more than the margin are paid: in
    proportion to their scores ("score"), or to how far they beat the base model ("gain"). Empty if none beats it."""
    paid = {hotkey: score for hotkey, score in confirmed.items() if score > base + contract.margin}
    amounts = {hotkey: score - base if contract.pay == "gain" else score for hotkey, score in paid.items()}
    total = sum(amounts.values())
    return {hotkey: amount / total for hotkey, amount in sorted(amounts.items())} if total > 0 else {}
