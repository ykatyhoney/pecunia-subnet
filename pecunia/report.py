"""Validator reports under contract-v2: what a validator publishes about a round, and how reports become results.

After evaluating a round a validator writes a report: the score of every package on every exam document it
ran. It commits the report's hash on chain before the round's report time and publishes the report after it,
so no validator can copy another's. The round's results are then the stake-weighted median of the published
scores, per package and document, counting only what validators with at least half of the reporting stake
ran, and every validator computes its weights from those results. That is what lets validators on different
hardware set the same weights although their own numbers differ a little.

A validator whose own scores differ from the results by more than the contract's tolerance disputes them: it
says so and uses its own.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

REPORT_VERSION = "report-v1"
PREFIX = "report:"
COMMITMENT = re.compile(r"report:(?P<round>[0-9]{1,10}):(?P<digest>[0-9a-f]{64})")
MAX_REPORT_BYTES = 16 << 20  # a full report (256 packages on 320 documents) is a few megabytes
DECIMALS = 6  # scores are rounded before hashing, so a report's bytes do not depend on float formatting


def commitment(round_index: int, digest: str) -> str:
    """The on-chain text that binds a validator to its report of a round."""
    return f"{PREFIX}{round_index}:{digest}"


def parse_commitment(text) -> tuple[int, str] | None:
    match = COMMITMENT.fullmatch(text.strip()) if isinstance(text, str) else None
    return (int(match["round"]), match["digest"]) if match else None


def build(*, round_index: int, exam_digest: str, contract_version: str, hotkey: str, scores: dict, outcomes: dict,
          entries: dict, ledger: dict, strikes: dict, cooldowns: dict) -> dict:
    """A report. scores: package -> {document: score}; outcomes: package -> what happened to it (cut-off answers,
    whether it ran the whole exam, an error); entries: hotkey -> {"package", "block"} as this validator ranked
    them; ledger, strikes and cooldowns: its record ages and penalties, published so they can be checked."""
    return {
        "report": REPORT_VERSION, "round": round_index, "exam": exam_digest, "contract": contract_version,
        "validator": hotkey,
        "scores": {package: {d: round(float(s), DECIMALS) for d, s in sorted(found.items())}
                   for package, found in sorted(scores.items())},
        "outcomes": outcomes, "entries": entries, "ledger": ledger, "strikes": strikes, "cooldowns": cooldowns,
    }


def encode(report: dict) -> bytes:
    """Canonical bytes of a report: the same report always hashes the same."""
    return json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode(data: bytes, round_index: int, exam_digest: str, hotkey: str) -> dict | None:
    """What is usable of a published report: {"scores": {package: {document: score}}, "ledger": {mark: round}}, or
    None if it is not that hotkey's report of that round and exam.

    The report names its validator inside the bytes its hash covers, so a hotkey that commits another validator's
    hash and republishes that report is refused: its stake would otherwise count twice. Scores outside 0 to 1,
    and anything that is not a number, are dropped.
    """
    if not isinstance(data, (bytes, bytearray)) or len(data) > MAX_REPORT_BYTES:
        return None
    try:
        report = json.loads(data)
    except (ValueError, RecursionError):
        return None
    if (not isinstance(report, dict) or report.get("report") != REPORT_VERSION or report.get("round") != round_index
            or report.get("exam") != exam_digest or report.get("validator") != hotkey
            or not isinstance(report.get("scores"), dict)):
        return None
    scores = {}
    for package, found in report["scores"].items():
        if isinstance(found, dict):
            kept = {d: float(s) for d, s in found.items()
                    if type(s) in (int, float) and not math.isnan(s) and 0 <= s <= 1}
            if kept:
                scores[package] = kept
    ledger = report.get("ledger")
    ledger = {mark: first for mark, first in ledger.items()
              if type(first) is int and 0 <= first <= round_index} if isinstance(ledger, dict) else {}
    return {"scores": scores, "ledger": ledger}


def backed(values: list[tuple[float, float]], total: float) -> float | None:
    """The lowest of the (value, stake) values that half of `total` stake holds to be high enough and half holds
    to be low enough: the stake at or below it and the stake at or above it both reach total / 2. None if there
    is no such value, which is the case whenever those who gave a value hold too little of the stake."""
    ordered = sorted((v, w) for v, w in values if w > 0)
    below = 0.0
    for index, (value, weight) in enumerate(ordered):
        below += weight
        if index + 1 < len(ordered) and ordered[index + 1][0] == value:
            continue  # count every report of the same value before judging it
        above = sum(w for v, w in ordered if v >= value)
        if 2 * below >= total - 1e-9 and 2 * above >= total - 1e-9:
            return value
    return None


def median(reports: list[tuple[float, dict]]) -> dict:
    """The round's results from (stake, scores) reports: per package and document, the stake-weighted median of
    the scores published for it.

    A score becomes a result only if half of the stake behind all the reports stands on each side of it (backed).
    Validators that did not run a pair count as silent, not as agreeing. So a validator with less than half of
    the stake can never decide a score alone, not even for what the others left out (the documents past the
    qualifier of a package they stopped, for example). Without any stake behind the reports, every report counts
    the same.
    """
    if not any(stake > 0 for stake, _ in reports):
        reports = [(1.0, scores) for _, scores in reports]
    total = sum(stake for stake, _ in reports if stake > 0)
    seen: dict = {}
    for stake, scores in reports:
        for package, found in scores.items():
            for document, score in found.items():
                seen.setdefault(package, {}).setdefault(document, []).append((score, stake))
    results: dict = {}
    for package, found in seen.items():
        for document, values in found.items():
            value = backed(values, total)
            if value is not None:
                results.setdefault(package, {})[document] = value
    return results


def ages(reports: list[tuple[float, dict]]) -> dict:
    """mark -> the round a record was first one, from (stake, ledger) reports, for the marks that have half of the
    stake behind all the reports on each side of that round (backed), as a score needs. A report that does not
    list a mark is silent about it, so a validator with less than half of the stake cannot give a record an age
    alone. Without any stake behind the reports, every report counts the same."""
    if not any(stake > 0 for stake, _ in reports):
        reports = [(1.0, ledger) for _, ledger in reports]
    total = sum(stake for stake, _ in reports if stake > 0)
    seen: dict = {}
    for stake, ledger in reports:
        for mark, first in ledger.items():
            seen.setdefault(mark, []).append((first, stake))
    found = {mark: backed(values, total) for mark, values in seen.items()}
    return {mark: first for mark, first in found.items() if first is not None}


def disputes(own: dict, results: dict, weights: dict, tolerance: float) -> dict:
    """package -> how far this validator's scores are from the results, for the packages where the weighted mean
    absolute difference over the documents it ran exceeds the tolerance."""
    found = {}
    for package, scores in own.items():
        other = results.get(package, {})
        shared = [d for d in scores if d in other and weights.get(d, 0) > 0]
        total = sum(weights[d] for d in shared)
        if total > 0:
            distance = sum(weights[d] * abs(scores[d] - other[d]) for d in shared) / total
            if distance > tolerance:
                found[package] = distance
    return found


class LocalReports:
    """Published reports in a folder, <root>/<round>/<hotkey>.json: a shared disk or a synced bucket, and the
    stand-in for tests and dry runs."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, round_index: int, hotkey: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", hotkey):
            raise ValueError(f"not a hotkey that can name a file: {hotkey[:80]!r}")
        return self.root / str(round_index) / f"{hotkey}.json"

    def publish(self, round_index: int, hotkey: str, data: bytes) -> Path:
        path = self._path(round_index, hotkey)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.chmod(tmp, 0o644)  # published: readable by the other validators sharing the folder, whatever the umask
        tmp.replace(path)
        return path

    def fetch(self, round_index: int, hotkey: str) -> bytes | None:
        try:
            path = self._path(round_index, hotkey)
            if not path.is_file() or path.stat().st_size > MAX_REPORT_BYTES:
                return None
            return path.read_bytes()
        except (OSError, ValueError):
            return None
