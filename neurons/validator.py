"""Pecunia validator: read every miner's committed adapter, score it on the round's documents, and set weights.

The contract file decides how. Under contract-v1.2 (contract.json) a competition runs every week: a
submission is a paid commitment, scored by each validator on documents it draws from a hidden benchmark on its
own disk, and each hotkey is paid for its best submission of the week (see "contract-v1.2" further down):

  python neurons/validator.py --netuid N --wallet.name validator --wallet.hotkey default \
      --benchmark /data/hidden/manifests/*.jsonl --model-dir /models/Qwen3-VL-8B-Instruct

Under contract-v1.1 (contract-v1.1.json, described below) one validator scores adapters on a hidden
benchmark in rounds of blocks, the same command with --contract contract-v1.1.json.

Under contract-v2 (contract-v2.json; docs/rounds.md) every round has a public exam that opens after
the submission deadline, validators publish their scores, and weights pay for proven progress:

  python neurons/validator.py --contract contract-v2.json --netuid N --wallet.name validator \
      --exams /data/exams --model-dir /models/Qwen3-VL-8B-Instruct

Under contract-v1.1, a round lasts contract.round_blocks blocks and uses one fixed sample of the benchmark, so every
adapter in a round is scored on the same documents; if the pool's files, the contract, the scorer's
files or the subnet change mid-round, the round starts over. The plain base model is scored too.

Each pass reads the commitments and resolves each new one on Hugging Face: from the revision's file
list and its adapter_config.json, without downloading the weights, it learns the package (weights
plus config). Submissions rank by the first block their hotkey committed that package and are
evaluated in that order, at most contract.max_evaluations_per_hotkey per hotkey and round; each
package is evaluated once per round, whoever committed it.

A hotkey holds a package while it is its current commitment's, and keeps holding it, and being
judged by it, while a new commitment is still being read. A record its hotkey stops holding
(replaced, or the hotkey left) stays in the ranking as a ghost, still scored and paid to its hotkey
while registered, as long as another hotkey holds a package first committed during the record's
time, or has a ghost from then; otherwise a copy made then would rank as the original once the
original moved on. First blocks are kept only for packages held or ghosted, so a package dropped and
committed again ranks at its new block; a commitment whose repo was not readable when first tried
(private, gated or missing) is tried again at the start of every pass and ranks from when it is read. Ownership of a
set of weights always counts from the on-chain commitment. Commitments are read at the start of every
pass and again after every evaluation.

A downloaded package that copies one another hotkey committed earlier is not evaluated and scores nothing
(pecunia/duplicates.py, which needs numpy). It is judged from its weights, so a copy that was rescaled,
re-factored, padded, given added noise or mixed from several packages is found as well. Of two commitments
the earlier on chain keeps its package, also when it is read later. The sketches the check compares are kept
in --state-dir/sketches.

Weights are recomputed after every evaluation and set whenever the chain's rate limit allows. While
any submission is still waiting to be read or scored, the weights of the last complete ranking stay.
Failures that may pass are retried; one scores nothing for the round once it has lasted
contract.max_retry_blocks, counted from the last pass in which every request of the same kind (reads,
or downloads) failed, and requests of that kind have worked for others since. Problems on this
machine never count against a miner. State lives in
--state-dir/state.json (under contract-v1.1 aggregate scores only; under contract-v1.2 also the per-document
results of the weeks kept; never publish it) and is tied to one network and subnet.

With --status-url the validator also sends a heartbeat, signed by its hotkey, to that address every 30
seconds: its state, the round, the evaluation under way and the last result (pecunia/status.py). Nothing else
is sent.

--fake-chain, --local-hub and --echo-engine replace the network, Hugging Face and the model, for
dry runs without a GPU.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runs from a checkout without installing

from pecunia import benchmark, chain as chains, contract as contracts, prompt, scoring, weights  # noqa: E402
from pecunia import exam as exams, model_files, penalties, report as reports, rounds, signer as signers  # noqa: E402
from pecunia import __version__, status as statuses, weekly  # noqa: E402
from pecunia.adapter import REQUIRED, AdapterError, check, max_weights_bytes, sha256_file  # noqa: E402
from pecunia.commitment import Submission  # noqa: E402
from pecunia.evaluation import check_versions, evaluate, examine, score_week  # noqa: E402
from pecunia.hub import FetchError, HfHub, LocalHub, Resolved  # noqa: E402
from pecunia.inference import AdapterRejected, BenchmarkUnreadable, EchoEngine, EngineFailure, VLLMEngine  # noqa: E402

log = logging.getLogger("pecunia.validator")
BASE = "base-model"
BASELINE = "baseline"  # contract-v2: the season's reference (an adapter the contract names, or the base model)
EVALUATION_ATTEMPTS = 3  # tries, within a round, at an evaluation that fails for no reason the adapter can be blamed for
CHECK_ATTEMPTS = 3  # tries, a pass apart, at a copy check that fails, before the package goes on unchecked
MIN_FREE_BYTES = 2 << 30  # a package is not downloaded if that would leave less free space on its disk
NOW = statuses.Status()  # what this validator is doing, for the status heartbeat (--status-url)


class StateMismatch(Exception):
    """The state file belongs to another network or subnet."""


class EvaluationFailed(Exception):
    """An evaluation failed for a reason that does not prove the adapter at fault (out of memory, a bug): it is
    tried again."""


class CheckFailed(Exception):
    """The copy check of a package failed, for a reason that does not prove the package at fault: it is tried
    again."""


class State:
    """What this validator knows, in a JSON file.

    For the round: results by package (and the base model), commitments that score nothing and
    why, failures being retried, and evaluations run per hotkey. Across rounds: each commitment's
    package, the package each hotkey holds, first blocks, the first hotkey to commit each set of
    weights, the ghosts, the records and weights of the last complete ranking, and the packages checked for
    copies with the copies found.
    """

    def __init__(self, path: Path, chain: str = ""):
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if chain and data.get("chain", chain) != chain:
            raise StateMismatch(f"{path} holds the state for {data['chain']}, not {chain}: use another --state-dir")
        self.chain = data.get("chain", chain)
        self.round = data.get("round")
        self.fingerprint = data.get("fingerprint")
        self.results = data.get("results", {})        # package (or BASE) -> {"score", "categories", "error"}
        self.failures = data.get("failures", {})      # commitment key -> why it scores nothing this round
        self.retries = data.get("retries", {})        # commitment key -> [block its failures began, "read" or "download"]
        self.evaluated = data.get("evaluated", {})    # hotkey -> evaluations run for it this round
        self.attempts = data.get("attempts", {})      # package -> evaluations this round that failed, not by its fault
        self.reads_ok = data.get("reads_ok", -1)      # last block at which a commitment was read
        self.downloads_ok = data.get("downloads_ok", -1)  # last block at which a package was downloaded
        self.late = data.get("late", {})              # commitment key -> block its repo was first unreadable, until read
        self.resolved = data.get("resolved", {})      # commitment key -> {"hotkey", "commitment", Resolved fields}
        self.held = data.get("held", {})              # hotkey -> key of the commitment whose package it holds
        self.first_seen = data.get("first_seen", {})  # "hotkey|package" -> first commitment block, while held or ghosted
        self.origin = data.get("origin", {})          # weights sha256 -> [first block, first hotkey]
        self.ghosts = data.get("ghosts", {})          # commitment key -> {"block", "until"}
        self.records = data.get("records", [])        # "hotkey|package" of the records in the last complete ranking
        self.recent = data.get("recent", [])          # "hotkey|package" of records seen since the last complete ranking
        self.settled = data.get("settled", {})        # hotkey -> weight in the last complete ranking that paid
        self.weights = data.get("weights", {})        # uid -> weight, as last set
        # contract-v2 only. Scores per document live in files next to the state (RoundFiles), not in it.
        self.exam = data.get("exam", {})              # the round under way: its entries, outcomes and progress
        self.read_at = data.get("read_at", {})        # commitment key -> chain time it was first read
        self.ledger = data.get("ledger", {})          # "hotkey|package" -> round it first became a record
        self.strikes = data.get("strikes", {})        # hotkey -> [[round, reason], ...] (penalties.py)
        self.cooldowns = data.get("cooldowns", {})    # hotkey -> first round its packages are evaluated again
        self.struck = data.get("struck", {})          # commitment key -> the faults it is out for until replaced
        self.runs = data.get("runs", {})              # package -> rounds this validator evaluated it in, while kept
        self.settled_round = data.get("settled_round")  # last round whose weights were worked out
        self.prints = data.get("prints", {})          # package -> [commitment block, hotkey], once checked for copies
        self.copies = data.get("copies", {})          # package -> the earlier package it copies, and how much of it
        # contract-v1.2 only. Per-document results of the weeks kept are in it: keep it private.
        self.weeks = data.get("weeks", {})            # week -> its documents, the base model's results and its packs
        self.receipts_upto = data.get("receipts_upto")  # the last block whose receipts were read
        self.secret = data.get("secret") or secrets.token_hex(16)  # seeds what only this validator may predict

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        # Private: the state names what this validator knows, and its secret seeds the audit sample nobody else
        # may predict. Created unreadable for others, not narrowed afterwards.
        fields = ("chain", "round", "fingerprint", "results", "failures", "retries", "evaluated", "attempts", "reads_ok",
                  "downloads_ok", "late", "resolved", "held", "first_seen", "origin", "ghosts", "records", "recent",
                  "settled", "weights", "exam", "read_at", "ledger", "strikes", "cooldowns", "struck", "runs",
                  "settled_round", "prints", "copies", "weeks", "receipts_upto", "secret")
        descriptor = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.chmod(tmp, 0o600)  # also when an older release left the file readable
        with os.fdopen(descriptor, "w", encoding="utf-8") as f:
            f.write(json.dumps({f: getattr(self, f) for f in fields}, indent=2) + "\n")
        tmp.replace(self.path)

    def start_round(self, index: int, fingerprint: str) -> None:
        self.round, self.fingerprint = index, fingerprint
        self.results, self.failures, self.retries, self.evaluated, self.attempts = {}, {}, {}, {}, {}
        self.save()

    def evaluations(self, hotkey: str) -> int:
        return self.evaluated.get(hotkey, 0)

    def package(self, key: str) -> Resolved:
        info = self.resolved[key]
        return Resolved(**{f.name: info[f.name] for f in dataclasses.fields(Resolved)})

    def first_block(self, hotkey: str, key: str) -> int:
        return self.first_seen[f"{hotkey}|{self.resolved[key]['package']}"]

    def rank(self, hotkey: str, key: str, committed: int) -> int:
        """The block a submission ranks by: the first block its hotkey committed its package. Before it is read
        it may be the package the hotkey holds, or one of its ghosts', so it may rank as early as those."""
        if key in self.resolved:
            return self.first_block(hotkey, key)
        earlier = [g["block"] for k, g in self.ghosts.items() if self.resolved[k]["hotkey"] == hotkey]
        if hotkey in self.held:
            earlier.append(self.first_block(hotkey, self.held[hotkey]))
        return min([committed, *earlier])

    def note(self, key: str, hotkey: str, committed: int, commitment: str, found: Resolved, on_chain: int) -> None:
        """Remember a resolved commitment, its package's first block for this hotkey (`committed`), and the weights'
        first owner, by the commitment's block on chain: nobody can commit weights before they are public."""
        self.resolved[key] = {"hotkey": hotkey, "commitment": commitment, "block": on_chain,
                              **dataclasses.asdict(found)}
        seen = f"{hotkey}|{found.package}"
        self.first_seen[seen] = min(self.first_seen.get(seen, committed), committed)
        owner = self.origin.get(found.sha256)
        if owner is None or (on_chain, hotkey) < tuple(owner):
            self.origin[found.sha256] = [on_chain, hotkey]

    def fail(self, key: str, error: str) -> None:
        self.failures[key] = error[:300]
        self.retries.pop(key, None)

    def retry(self, key: str, block: int, contract, error: str, stage: str) -> bool:
        """Note a failure that may pass, at reading ("read") or downloading ("download"). It scores nothing for the
        round once it has lasted contract.max_retry_blocks and requests of that kind have worked for others since
        it began. Returns whether it now scores nothing."""
        first = self.retries.setdefault(key, [block, stage])[0]
        working = self.reads_ok if stage == "read" else self.downloads_ok
        if block - first >= contract.max_retry_blocks and working > first:
            self.fail(key, f"Hugging Face kept failing for {block - first} blocks: {error}")
            return True
        return False

    def outage(self, stage: str, block: int) -> None:
        """Every request of this kind failed in a pass: an outage, so the failures of that kind start over."""
        for key, (_, kind) in self.retries.items():
            if kind == stage:
                self.retries[key] = [block, kind]


_DIGESTS: dict = {}


def file_digest(path: Path) -> str:
    """sha256 of a file, cached while its size and modification time stay the same."""
    try:
        stat = path.stat()
    except OSError:
        return "missing"
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _DIGESTS:
        _DIGESTS[key] = sha256_file(path)
    return _DIGESTS[key]


def fingerprint(contract, netuid: int, documents: list) -> str:
    """What a round's results depend on besides the adapters: the contract, the subnet, the scorer's files
    from pecunia-datasets, and every document's manifest entry, ground truth, page images and OCR."""
    h = hashlib.sha256(json.dumps([dataclasses.asdict(contract), netuid, scoring.contract_hashes()],
                                  sort_keys=True).encode())
    for d in documents:
        h.update(json.dumps([d.entry, d.gt], sort_keys=True, default=str).encode())
        for path in (*d.pages, *d.ocr):
            h.update(file_digest(path).encode())
    return h.hexdigest()


_IGNORED: set = set()


def current_submissions(chain, neurons: dict) -> dict:
    """hotkey -> (commitment key, block, submission, commitment text) for every registered hotkey's valid commitment."""
    return submissions_of(chain.commitments(), neurons)


def submissions_of(commitments, neurons: dict) -> dict:
    """The valid submissions among `commitments`, for the hotkeys in `neurons` (hotkey -> Neuron)."""
    current = {}
    for c in commitments:
        if isinstance(c.data, str) and c.data.startswith((reports.PREFIX, exams.PREFIX)):
            continue  # a validator's commitment to its report, or the owner's to an exam (contract-v2): no submission
        submission = Submission.parse(c.data)
        neuron = neurons.get(c.hotkey)
        if neuron is not None and submission is None and (c.hotkey, c.data) not in _IGNORED:
            _IGNORED.add((c.hotkey, c.data))
            log.info("ignoring the commitment of %s: not a valid Pecunia commitment", c.hotkey)
        # A commitment older than the hotkey's registration belongs to an earlier registration.
        if neuron is not None and submission is not None and c.block >= neuron.registered_block:
            key = f"{c.hotkey}|{submission.repo}|{submission.revision}|{submission.sha}"
            current[c.hotkey] = (key, c.block, submission, c.data)
    return current


def failed(state: State, key: str, what: str, exc: FetchError, block: int, contract, stage: str,
           faults: list | None = None) -> None:
    """Record a failure to read ("read") or download ("download") a submission: retried later if it may pass,
    else it scores nothing this round. Problems on this machine are always retried, and a repo not readable
    when first read is tried again every pass and counts from when it is read. A failure that can only be the
    miner's doing (never one that lasted too long) is also added to `faults`, for contract-v2's penalties."""
    if exc.local:
        log.warning("%s: %s; a problem on this machine, retrying next pass", what, exc)
        return
    if stage == "read" and exc.unreadable:
        state.late.setdefault(key, block)
        log.warning("%s: %s; not readable yet: it will count from when it is read", what, exc)
        return
    if exc.transient and not state.retry(key, block, contract, str(exc), stage):
        log.warning("%s: %s; retrying next pass", what, exc)
        return
    if not exc.transient:
        state.fail(key, str(exc))
        if faults is not None and getattr(exc, "status", None) is None:
            faults.append(key)
    log.warning("%s: scores nothing this round: %s", what, state.failures[key])


def resolve(hub, state: State, contract, block: int, hotkey: str, key: str, committed: int,
            submission: Submission, commitment: str, faults: list | None = None) -> bool | None:
    """Read one commitment. Returns True if it was read, False if it failed in a way an outage could explain,
    None otherwise."""
    what = f"{submission.repo}@{submission.revision[:12]}"
    try:
        found = hub.resolve(submission, hotkey, max_weights_bytes(contract))
    except FetchError as exc:
        failed(state, key, what, exc, block, contract, "read", faults)
        return False if exc.transient and not exc.local else None
    except Exception as exc:  # whatever went wrong, one submission must not stop the pass
        log.exception("reading %s failed", what)
        state.fail(key, f"unexpected error: {str(exc)[:300]}")
        return None
    state.reads_ok = block
    state.retries.pop(key, None)
    ranked = block if state.late.pop(key, None) is not None else committed  # unreadable at first: counts from now
    state.note(key, hotkey, ranked, commitment, found, on_chain=committed)
    log.info("read %s: package %s, ranked at block %d", what, found.package[:12], state.rank(hotkey, key, ranked))
    return True


def hub_works(hub, state: State, contract, stage: str) -> bool:
    """Whether requests of this kind ("read" or "download") work right now for a commitment that is not failing:
    one that worked before is repeated (the commitment is read again, or the start of its weights is fetched).

    A pass in which every request of a kind failed looks the same during an outage and when the only submissions
    left to fetch are broken ones. This tells them apart. False also when there is nothing to repeat or the answer
    tells nothing (the other repo is gone, this machine has a problem): then it may be an outage."""
    tried = 0
    for key, info in list(state.resolved.items()):
        if key in state.retries or key in state.failures or tried >= 3:
            continue
        if stage == "download" and info["package"] not in state.results and info["package"] not in state.exam.get(
                "outcomes", {}):
            continue  # not fetched in this round (contract-v1 results, contract-v2 outcomes): its repo may be gone
        tried += 1
        try:
            if stage == "read":
                hub.resolve(Submission.parse(info["commitment"]), info["hotkey"], max_weights_bytes(contract))
            else:
                hub.probe(Submission.parse(info["commitment"]), state.package(key))
        except FetchError as exc:
            if exc.transient and not exc.local:
                return False  # what an outage looks like
            continue
        except Exception:  # a hub that cannot be probed, or anything else: no answer
            continue
        return True
    return False


def read_new(hub, state: State, contract, block: int, current: dict, outcomes: list, tried: set,
             faults: list | None = None) -> None:
    """Read every commitment past its grace period that is not read yet, nor failed this round, nor tried
    already in this pass: failures are retried once per pass."""
    for hotkey, (key, committed, submission, commitment) in sorted(current.items(), key=lambda i: (i[1][1], i[0])):
        if (key not in state.resolved and key not in state.failures and key not in tried
                and block - committed >= contract.publish_grace_blocks):
            tried.add(key)
            outcomes.append(resolve(hub, state, contract, block, hotkey, key, committed, submission, commitment,
                                    faults))


def track(state: State, current: dict, block: int, keep_also=(), keep_ghosts: bool = False) -> None:
    """Follow the package each hotkey holds. A record whose hotkey stops holding it (a new package, a new
    commitment that scores nothing this round, or leaving) becomes a ghost; a ghost its hotkey holds again
    is revived; a ghost whose time no other hotkey holds a package or a ghost from is dropped. First blocks
    are then forgotten for packages neither held nor ghosted. `keep_also` names commitment keys whose reading
    is to be remembered although they are not in `current`: under contract-v2, commitments made after the
    round's deadline. With `keep_ghosts` (contract-v2) no ghost is dropped: a record stays the bar for whatever
    comes after it, also for its own hotkey's next package, so a re-saved copy can never count as new."""
    def retire(hotkey: str, key: str, until: int) -> None:
        mark = f"{hotkey}|{state.resolved[key]['package']}"
        if (mark in state.records or mark in state.recent) and key not in state.ghosts:
            state.ghosts[key] = {"block": state.first_block(hotkey, key), "until": until}
            log.info("a record of %s stays in the ranking as a ghost", hotkey)

    for hotkey in sorted(set(state.held) | set(current)):
        old = state.held.get(hotkey)
        new, committed = current[hotkey][:2] if hotkey in current else (None, block)
        if new == old:
            continue
        if new in state.resolved:
            if old is not None and state.resolved[old]["package"] != state.resolved[new]["package"]:
                retire(hotkey, old, committed)
            state.held[hotkey] = new
        elif new is None or new in state.failures:  # left, or the new commitment scores nothing this round
            if old is not None:
                retire(hotkey, old, committed)
                del state.held[hotkey]
        # Otherwise the new commitment is still being read and may hold the same package: keep the old one.

    for key in list(state.ghosts):
        hotkey, package = state.resolved[key]["hotkey"], state.resolved[key]["package"]
        if hotkey in state.held and state.resolved[state.held[hotkey]]["package"] == package:
            del state.ghosts[key]  # held again: a current submission once more, at its first block
    while not keep_ghosts:  # dropping a ghost can leave another without a rival from its time
        holdings = [(hotkey, state.first_block(hotkey, key)) for hotkey, key in state.held.items()]
        holdings += [(state.resolved[key]["hotkey"], g["block"]) for key, g in state.ghosts.items()]
        stale = [key for key, g in state.ghosts.items()
                 if not any(g["block"] < b <= g["until"] for h, b in holdings if h != state.resolved[key]["hotkey"])]
        if not stale:
            break
        for key in stale:
            del state.ghosts[key]

    live = {f"{hotkey}|{state.resolved[key]['package']}" for hotkey, key in state.held.items()}
    live |= {f"{state.resolved[key]['hotkey']}|{state.resolved[key]['package']}" for key in state.ghosts}
    live |= {f"{state.resolved[key]['hotkey']}|{state.resolved[key]['package']}" for key in keep_also
             if key in state.resolved}  # read already, waiting for its round: its first block is still needed
    state.first_seen = {k: b for k, b in state.first_seen.items() if k in live}
    keep = {entry[0] for entry in current.values()} | set(state.held.values()) | set(state.ghosts) | set(keep_also)
    state.resolved = {key: info for key, info in state.resolved.items() if key in keep}
    state.late = {key: b for key, b in state.late.items() if key in keep}


def judged_by(state: State, current: dict) -> dict:
    """hotkey -> the commitment key it is judged by: its current one once read, else the one it holds."""
    judged = {}
    for hotkey, (key, _, _, _) in current.items():
        if key in state.resolved:
            judged[hotkey] = key
        elif hotkey in state.held:
            judged[hotkey] = state.held[hotkey]
    return judged


def queue(state: State, current: dict) -> list[tuple[str, str]]:
    """(hotkey, commitment key) of every submission hotkeys are judged by, and of every ghost, in ranking order."""
    items = [(state.first_block(hotkey, key), hotkey, key) for hotkey, key in judged_by(state, current).items()]
    items += [(g["block"], state.resolved[key]["hotkey"], key) for key, g in state.ghosts.items()]
    return [(hotkey, key) for _, hotkey, key in sorted(items)]


def require_room(folder: Path, package: Resolved) -> None:
    """Refuse to download a package that would leave less than MIN_FREE_BYTES free where it goes. A full disk is
    this machine's problem and blames no miner, but it stops every evaluation and can break the state file; it is
    better caught while there is still room, and said loudly."""
    probe = Path(folder)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError as exc:
        raise FetchError(f"local error: {str(exc)[:200]}", local=True) from None
    needed = package.size + package.config_size + MIN_FREE_BYTES
    if free < needed:
        log.error("the disk holding %s has %d MB free; a package needs %d MB plus %d MB to spare: free some space",
                  probe, free >> 20, (package.size + package.config_size) >> 20, MIN_FREE_BYTES >> 20)
        raise FetchError(f"local error: only {free >> 20} MB free on the disk", local=True)


def committed_at(state: State, key: str, block: int) -> int:
    """The block of commitment `key` on chain. For one read by a release that did not keep it: the first block of
    its weights if this hotkey committed them first, else the first block it ranks by, else `block`."""
    info = state.resolved[key]
    if "block" in info:
        return info["block"]
    owner = state.origin.get(info["sha256"])
    if owner is not None and owner[1] == info["hotkey"]:
        return owner[0]
    return state.first_seen.get(f"{info['hotkey']}|{info['package']}", block)


def copied_from(state: State, package: str) -> str | None:
    """The hotkey whose earlier package `package` copies, following a copy of a copy back to the first; None if
    it is no copy."""
    copy, seen = state.copies.get(package), {package}
    while copy is not None and copy["of"] in state.copies and copy["of"] not in seen:
        seen.add(copy["of"])
        copy = state.copies[copy["of"]]
    return None if copy is None else copy["hotkey"]


def refusal(state: State, package: str) -> str | None:
    """Why a package scores nothing without being evaluated, or None: it copies a package another hotkey
    committed earlier."""
    hotkey = copied_from(state, package)
    return None if hotkey is None else f"a copy of a package {hotkey} committed earlier"


def check_copies(gate, state: State, key: str, folder: Path, block: int) -> list | None:
    """Check the package of commitment `key`, downloaded and checked in `folder`, for copies (duplicates.Gate).
    Returns the packages found to be copies, this one included if it is one. When the check itself fails, nothing
    is decided and it returns None: the package is to be checked again in a later pass. After CHECK_ATTEMPTS
    failures it goes on unchecked for good, and the result is []."""
    info = state.resolved[key]
    hotkey, package, first = info["hotkey"], info["package"], committed_at(state, key, block)
    try:
        found = gate.check(state.prints, state.copies, package, folder, hotkey, first)
    except Exception:
        tries = gate.failures[package] = gate.failures.get(package, 0) + 1
        if tries < CHECK_ATTEMPTS:
            log.exception("the copy check of package %s failed (try %d of %d); it is tried again next pass",
                          package[:12], tries, CHECK_ATTEMPTS)
            return None
        log.exception("the copy check of package %s failed %d times; it goes on unchecked", package[:12], tries)
        state.prints.setdefault(package, [first, hotkey])
        return []
    gate.failures.pop(package, None)
    for name in sorted(found, key=lambda name: name == package):  # this package's own refusal is shown last
        copy = state.copies[name]
        log.warning("package %s copies package %s of %s (explained %.2f, containment %.2f, similarity %.2f): it "
                    "scores nothing", name[:12], copy["of"][:12], copy["hotkey"], copy["explained"],
                    copy["containment"], copy["similarity"])
        holders = {i["hotkey"] for i in state.resolved.values() if i["package"] == name}
        for holder in sorted(holders, key=lambda h: h == hotkey):
            NOW.refused(holder, "copy", copied_from(state, name))
    return found


def score_package(submission: Submission, package: Resolved, hub, engine, contract, documents, work_dir: Path,
                  copied=None) -> dict:
    """Download, check and evaluate one package in a scratch folder that is deleted afterwards. `copied`, given the
    checked package's folder, says why it is not to be evaluated (a copy of an earlier package), or None.

    Raises FetchError when it cannot be downloaded, EngineFailure when the engine itself broke, and
    EvaluationFailed when the evaluation failed without the adapter being shown at fault.
    """
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=work_dir)
    except OSError as exc:
        raise FetchError(f"local error: {str(exc)[:200]}", local=True) from None
    try:  # the round's OCR, read before anything the miner sent is touched
        for d in documents:
            prompt.build(d, contract.max_pages)
    except OSError as exc:
        raise FetchError(f"local error reading the benchmark: {str(exc)[:200]}", local=True) from None
    with scratch:
        require_room(Path(scratch.name), package)
        folder = hub.download(submission, package, Path(scratch.name) / "adapter")
        try:
            check(folder, contract)
        except AdapterError as exc:
            return {"score": None, "categories": None, "error": f"package: {str(exc)[:300]}"}
        except OSError as exc:
            raise FetchError(f"local error: {str(exc)[:200]}", local=True) from None
        refused = None if copied is None else copied(folder)
        if refused is not None:
            return {"score": None, "categories": None, "error": refused}
        try:
            report = evaluate(engine, folder, documents, contract)
        except EngineFailure:
            raise
        except BenchmarkUnreadable as exc:
            raise FetchError(f"local error reading the benchmark: {str(exc)[:200]}", local=True) from None
        except AdapterRejected as exc:  # the engine could not load it: the adapter's fault, and final
            return {"score": None, "categories": None, "error": f"evaluation failed: {str(exc)[:300]}"}
        except Exception as exc:  # out of memory, a bug: nothing that proves the adapter at fault
            log.exception("evaluating %s failed", submission.repo)
            raise EvaluationFailed(str(exc)[:300]) from None
    return {"score": report["final_score"], "categories": report["categories"], "error": None}


def carried_over(settled: dict, uids: dict) -> dict[int, float]:
    """The last complete weights, for the hotkeys still registered."""
    raw = {}
    for hotkey, w in settled.items():
        uid = uids.get(hotkey)  # a share an older release kept for the owner's uid names no hotkey: it is dropped
        if uid is not None:
            raw[uid] = raw.get(uid, 0.0) + w
    total = sum(raw.values())
    return {uid: w / total for uid, w in raw.items()} if total > 0 else {}


def without_owner(chain, new: dict[int, float]) -> dict[int, float]:
    """`new` without the subnet owner's uids, scaled back up to sum to 1. No weight is ever set on them: what they
    would earn as miners is burned."""
    owned = chain.owner_uids()
    kept = {uid: w for uid, w in new.items() if uid not in owned and w > 0}
    total = sum(kept.values())
    return {uid: w / total for uid, w in kept.items()} if total > 0 else {}


def own_first(found: list) -> list:
    """`found`: (package, the hotkey that owns its weights or None, ranked entry, anything) for every entry of a
    ranking. Where the owner of a package's weights is in the ranking with that package, the copies other hotkeys
    hold are left out, and the owner ranks from the earliest block any of them had.

    An exact copy is the owner's package: it has the owner's score and is nobody else's to raise the bar with. It
    matters when the owner's repo could not be read at first. The owner then ranks from the block it was read, a
    copy committed in between ranks before it, and the owner would have to beat its own package by the margin:
    nobody would be paid for it. A copy does show that the package could be read from its block on, so that is
    where the owner ranks. While the owner is not in the ranking, copies stay: unpaid, but still the bar."""
    first, owned = {}, set()
    for package, owner, entry, _ in found:
        first[package] = min(first.get(package, entry.block), entry.block)
        if entry.hotkey == owner:
            owned.add(package)
    return [(package, owner, dataclasses.replace(entry, block=first[package]) if entry.hotkey == owner else entry, extra)
            for package, owner, entry, extra in found if package not in owned or entry.hotkey == owner]


def weigh(chain, contract, state: State, current: dict, block: int, dry_run: bool) -> dict[int, float]:
    """Weights from the round's results so far, set if the chain allows; returns them (empty if none)."""
    uids = {n.hotkey: n.uid for n in chain.neurons()}  # read again: a uid can change hands during a long pass
    judged = judged_by(state, current)
    found, pending = [], []
    for hotkey, (key, committed, _, _) in current.items():
        # A first commitment not read yet holds back whatever may rank after it, once its grace period is over.
        if (hotkey not in judged and key not in state.failures and key not in state.late
                and block - committed >= contract.publish_grace_blocks):
            pending.append((state.rank(hotkey, key, committed), hotkey))
    items = [(hotkey, key, False) for hotkey, key in judged.items()]
    items += [(state.resolved[key]["hotkey"], key, True) for key in state.ghosts]
    for hotkey, key, ghost in items:
        if key in state.failures:
            continue
        info = state.resolved[key]
        rank = state.ghosts[key]["block"] if ghost else state.first_block(hotkey, key)
        result = state.results.get(info["package"])
        if result is None:
            if not ghost and state.evaluations(hotkey) >= contract.max_evaluations_per_hotkey:
                continue  # over its cap: it waits for the next round and counts as absent in this one
            pending.append((rank, hotkey))
            continue
        if result["score"] is None:
            continue
        owner = state.origin.get(info["sha256"])
        paid = hotkey in uids and owner is not None and owner[1] == hotkey  # copies of others' weights are not
        entry = weights.Entry(uids[hotkey] if paid else None, hotkey, rank, result["score"])
        found.append((info["package"], owner[1] if owner else None, entry, key))
    found = own_first(found)
    entries, keys = [entry for _, _, entry, _ in found], {id(entry): key for _, _, entry, key in found}
    cut, everything = (min(pending) if pending else None), list(entries)
    if cut is not None:
        entries = [e for e in entries if (e.block, e.hotkey) < cut]

    base, margin = state.results[BASE]["score"], contract.first_mover_margin

    def marks(found: list) -> list:
        return sorted({f"{e.hotkey}|{state.resolved[keys[id(e)]]['package']}" for e, _ in found})
    state.recent = sorted(set(state.recent) | set(marks(weights.records(everything, base, margin))))
    new = without_owner(chain, weights.weights(entries, base, margin))
    if cut is None:  # every submission is scored: the ranking is complete
        state.records, state.recent = marks(weights.records(entries, base, margin)), []
        holders = {e.uid: e.hotkey for e in entries if e.uid is not None}
        if new:
            state.settled = {holders[uid]: w for uid, w in new.items()}
    if (cut is not None or not new) and state.settled:  # waiting, or nothing paid: the last weights that paid stay
        carried = without_owner(chain, carried_over(state.settled, uids))
        if carried:
            log.info("the ranking is not complete; the last complete weights stay" if cut is not None
                     else "no adapter is a paid record; the last weights that paid one stay")
            new = carried
    state.save()
    if not new:
        if cut is not None:
            log.info("no record yet before a submission still waiting; weights unchanged")
        else:
            log.info("no adapter is a paid record, and no earlier weights stand; no weights set")
        return {}
    if dry_run:
        log.info("dry run; would set weights %s", new)
    elif chain.can_set_weights():
        before = NOW.set("setting_weights")
        try:
            chain.set_weights(new)
        except Exception as exc:  # a refused update must not stop the evaluations; the next weighing tries again
            log.warning("setting weights failed: %s", str(exc)[:300])
        else:
            state.weights = {str(uid): w for uid, w in new.items()}
            state.save()
            log.info("weights set: %s", new)
        NOW.set(before)
    return new


def step(chain, hub, engine, contract, netuid: int, pool: list, state: State, work_dir: Path,
         dry_run: bool = False, gate=None) -> dict[int, float]:
    """One pass: read new commitments, evaluate what is new in this round, updating weights after each evaluation.
    With `gate` (duplicates.Gate) every package is checked for copies once it is downloaded."""
    block = chain.block()
    index = block // contract.round_blocks
    NOW.resume(index)
    documents = benchmark.sample(pool, contract.documents_per_round, f"{contract.version}:{netuid}:{index}")
    inputs = fingerprint(contract, netuid, documents)
    if state.round != index or state.fingerprint != inputs:
        log.info("round %d starts (block %d)", index, block)
        state.start_round(index, inputs)

    if BASE not in state.results:
        NOW.begin("baseline", None, len(documents))
        report = evaluate(engine, None, documents, contract)
        NOW.end(report["final_score"], True, True)
        state.results[BASE] = {"score": report["final_score"], "categories": report["categories"], "error": None}
        state.save()
        log.info("base model scores %.4f on %d documents", report["final_score"], len(documents))

    reads, downloads = [], []  # outcomes this pass: True worked, False failed in a way an outage could explain
    tried: set = set()        # commitment keys read, or tried, in this pass

    def refresh() -> tuple[int, dict]:
        """Read the chain's commitments again, read the new ones and follow what each hotkey holds."""
        now = chain.block()
        found = current_submissions(chain, {n.hotkey: n for n in chain.neurons()})
        read_new(hub, state, contract, now, found, reads, tried)
        track(state, found, now)
        state.save()
        return now, found

    block, current = refresh()
    for hotkey, key in queue(state, current):
        ghost = key in state.ghosts
        if not ghost and judged_by(state, current).get(hotkey) != key:
            continue  # replaced since this pass began
        package = state.package(key)
        if package.package in state.results or key in state.failures:
            continue  # scored already, perhaps for another hotkey's copy
        if refusal(state, package.package) is not None:  # found to be a copy before: not downloaded again
            state.results[package.package] = {"score": None, "categories": None,
                                              "error": refusal(state, package.package)}
            state.save()
            continue
        if not ghost and state.evaluations(hotkey) >= contract.max_evaluations_per_hotkey:
            continue
        submission = Submission.parse(state.resolved[key]["commitment"])
        what = f"{'a ghost of ' if ghost else ''}{submission.repo}@{submission.revision[:12]}"
        log.info("evaluating %s", what)
        NOW.begin("exam", hotkey, len(documents))

        def copied(folder: Path, key: str = key, name: str = package.package) -> str | None:
            """The copy check, once the package is downloaded and checked. A package ranked after this one that
            copies it, and was scored before this one could be downloaded, scores nothing from now on. If the
            check itself fails, the package is downloaded and checked again in the next pass (CheckFailed)."""
            found = check_copies(gate, state, key, folder, block)
            if found is None:
                raise CheckFailed(f"the copy check of package {name[:12]} failed")
            for other in found:
                if other != name and other in state.results:
                    state.results[other] = {"score": None, "categories": None, "error": refusal(state, other)}
            return refusal(state, name)

        try:
            result = score_package(submission, package, hub, engine, contract, documents, work_dir,
                                   None if gate is None else copied)
        except FetchError as exc:
            NOW.end(None, False, False, 0)
            failed(state, key, what, exc, block, contract, "download")
            if exc.transient and not exc.local:
                downloads.append(False)
            state.save()
            continue
        except EngineFailure:
            raise
        except CheckFailed:  # fetching it worked; the check is tried again next pass, and counted by check_copies
            NOW.end(None, False, False)
            state.downloads_ok = block
            downloads.append(True)
            state.retries.pop(key, None)
            state.save()
            continue
        except Exception as exc:  # whatever went wrong, one submission must not stop the pass
            # One hiccup on this machine must not be a package's result for the whole round: it waits, holding
            # back what ranks after it as any unscored submission does, and is tried again in the next passes.
            NOW.end(None, False, False)
            failed_before = state.attempts.get(package.package, 0)
            state.attempts[package.package] = failed_before + 1
            kind = "evaluation failed" if isinstance(exc, EvaluationFailed) else "unexpected error"
            if not isinstance(exc, EvaluationFailed):
                log.exception("%s: unexpected error", what)
            if failed_before + 1 < EVALUATION_ATTEMPTS:
                log.warning("%s: %s: %s; trying again next pass", what, kind, str(exc)[:300])
                if isinstance(exc, EvaluationFailed):  # fetching it worked; only running it failed
                    state.downloads_ok = block
                    downloads.append(True)
                    state.retries.pop(key, None)
                state.save()
                continue
            result = {"score": None, "categories": None, "error": f"{kind}: {str(exc)[:300]}"}
        else:
            NOW.end(result["score"], True, result["error"] is None)
        state.downloads_ok = block
        downloads.append(True)
        state.retries.pop(key, None)
        state.results[package.package] = result
        if not ghost:
            state.evaluated[hotkey] = state.evaluations(hotkey) + 1
        state.save()
        log.info("%s scores %s", what, result["score"] if result["error"] is None else f"nothing ({result['error']})")
        block, current = refresh()
        weigh(chain, contract, state, current, block, dry_run)
    for stage, outcomes in (("read", reads), ("download", downloads)):
        if False in outcomes and True not in outcomes:
            if hub_works(hub, state, contract, stage):
                # Not an outage: the same kind of request works for another commitment, so these failures are
                # the submissions' own and their clocks run on. Without this check a broken submission that is
                # the only one left to fetch would look like an outage in every pass, never score nothing, and
                # hold back the ranking for good.
                if stage == "read":
                    state.reads_ok = block
                else:
                    state.downloads_ok = block
            else:
                log.warning("every %s failed this pass: treated as an outage", stage)
                state.outage(stage, block)
    return weigh(chain, contract, state, current, block, dry_run)


# ---------------------------------------------------------------------------------------------------------------
# contract-v2 (docs/rounds.md): rounds on the clock, a public exam per round, published reports, weights
# for proven progress. It reuses the reading, ownership and ghost bookkeeping above; what differs is when things
# happen.
#
#   reading    a commitment counts as read once this validator holds its own checked copy of the package
#   deadline   who takes part is read from the chain as it stood at the deadline, and only commitments read
#              before the exam opened count; the copy is what is evaluated, so nobody can publish only a lucky
#              adapter, or take one down after seeing the exam
#   exam       the reference first, then every package (what the others are measured against first, then the newer
#              ones): the qualifier, and the rest of the exam unless the package is too far behind to become a
#              record; it stops at the report time
#   report     the scores per document; its hash goes on chain, and the report is published after the report time
#   results    the stake-weighted median of the published scores; a validator far from it disputes and uses its own
#   weights    weights-v2 over the results of the last rounds, set from the settle time and sent again every pass
# ---------------------------------------------------------------------------------------------------------------

FINISH_ATTEMPTS = 3  # passes that may fail at settling the round before, before the new round opens without it


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


class RoundFiles:
    """Scores per document, on disk next to the state file so the state stays small:
    <root>/<round>/own/<package>.json is this validator's scores of one package, and
    <root>/<round>/results.json the round's results with the exam's document weights and invoices."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def save_scores(self, round_index: int, package: str, scores: dict) -> None:
        write_json(self.root / str(round_index) / "own" / f"{package}.json", scores)

    def scores(self, round_index: int) -> dict:
        folder = self.root / str(round_index) / "own"
        if not folder.is_dir():
            return {}
        return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))}

    def clear(self, round_index: int) -> None:
        shutil.rmtree(self.root / str(round_index), ignore_errors=True)

    def save_results(self, round_index: int, results: dict, weights: dict, groups: dict) -> None:
        write_json(self.root / str(round_index) / "results.json", {"weights": weights, "scores": results,
                                                                   "groups": groups})

    def rounds(self) -> list[int]:
        return sorted(int(p.name) for p in self.root.glob("*") if p.name.isdigit()) if self.root.is_dir() else []

    def settled(self) -> list[int]:
        return [r for r in self.rounds() if (self.root / str(r) / "results.json").is_file()]

    def history(self, rounds_back: int) -> list[dict]:
        """The results of the last `rounds_back` rounds that have any, oldest first."""
        return [json.loads((self.root / str(r) / "results.json").read_text(encoding="utf-8"))
                for r in self.settled()[-rounds_back:]]

    def prune(self, rounds_back: int) -> int | None:
        """Delete the rounds older than the last `rounds_back` settled ones (what history() reads); rounds that were
        never settled do not count towards the window. Returns the oldest round kept, or None if nothing was cut."""
        settled = self.settled()
        if len(settled) < rounds_back:
            return None
        oldest = settled[-rounds_back]
        for r in self.rounds():
            if r < oldest:
                self.clear(r)
        return oldest


def season_of(contract) -> str:
    """What a contract-v2 state belongs to: one base model. Records, ages and evidence mean nothing across two."""
    return f"{contract.base_model}@{contract.base_revision}"


def round_view(state: State, snapshot: dict, opens: int) -> dict:
    """hotkey -> (key, block, submission, commitment) each hotkey is judged by in a round.

    That is its commitment as it stood at the deadline, if this validator had read it before the exam opened.
    A hotkey whose new commitment was read too late, or not yet, is judged by the package it held before; one
    whose commitment cannot count at all (it was struck) is passed on as it is, so its old record retires.
    """
    view = {}
    for hotkey, entry in snapshot.items():
        key = entry[0]
        if (key in state.resolved and state.read_at.get(key, opens) < opens) or key in state.failures:
            view[hotkey] = entry
        elif hotkey in state.held:
            held = state.held[hotkey]
            text = state.resolved[held]["commitment"]
            view[hotkey] = (held, state.first_block(hotkey, held), Submission.parse(text), text)
    return view


def open_round(chain, state: State, contract, rnd, latest: dict, files: RoundFiles, cache: Path) -> None:
    """Begin a round: fix who takes part from the chain as it stood at the deadline."""
    block = chain.block_at(rnd.deadline)
    committed, registered = chain.commitments_at(block), chain.neurons_at(block)
    snapshot = submissions_of(committed, {n.hotkey: n for n in registered})
    on_chain = {entry[0] for entry in snapshot.values()} | {entry[0] for entry in latest.values()}
    # Only what a commitment was struck for keeps it out across rounds. Every other failure gets another try.
    state.failures = {k: v for k, v in state.failures.items() if k in on_chain and state.struck.get(k)}
    state.retries = {}
    view = round_view(state, snapshot, rnd.opens)
    track(state, view, block, keep_also=on_chain, keep_ghosts=True)
    state.struck = {k: v for k, v in state.struck.items() if k in on_chain}
    state.read_at = {k: t for k, t in state.read_at.items() if k in state.resolved}
    penalties.forget(state.strikes, state.cooldowns, rnd.index, contract)
    files.clear(rnd.index)
    # The fronts of the last ranking: what later packages were measured against, record or not. They are evaluated
    # before the others (run_exam). A round that was not settled keeps those of the round before it.
    last = state.exam.get("verdicts")
    fronts = (sorted(mark for mark, v in last.items() if (v["delta"] or 0) > 0) if last is not None
              else state.exam.get("fronts", []))
    state.exam = {"round": rnd.index, "block": block, "digest": None, "outcomes": {}, "attempts": {},
                  "reported": None, "published": False, "settled_with": None, "season": season_of(contract),
                  "baseline_package": state.exam.get("baseline_package"),
                  "baseline_resolved": state.exam.get("baseline_resolved"), "standing": list(state.records),
                  "fronts": fronts, "entries": {h: [e[0], e[1], e[3]] for h, e in sorted(view.items())},
                  # Fixed for the round: a strike earned during it starts its cooldown from the next round on.
                  "cooling": sorted(h for h in state.cooldowns if penalties.cooling(state.cooldowns, h, rnd.index)),
                  "anchor": exams.anchor(committed, registered, chain.owner_uid(), rnd.index)}
    wanted = {info["package"] for info in state.resolved.values()} | {state.exam["baseline_package"]}
    state.runs = {package: n for package, n in state.runs.items() if package in wanted}
    for kept in (cache.iterdir() if cache.is_dir() else ()):  # copies of packages nobody holds any more
        if kept.name not in wanted:
            shutil.rmtree(kept, ignore_errors=True)
    state.save()
    log.info("round %d: the exam opened at %s; %d hotkeys take part (commitments as of block %d)",
             rnd.index, rounds.utc(rnd.opens), len(judged_by(state, view)), block)


def cooling(state: State, hotkey: str) -> bool:
    """Whether the hotkey's new packages sit the round under way out: it was in cooldown when the round opened."""
    if "cooling" in state.exam:
        return hotkey in state.exam["cooling"]
    return penalties.cooling(state.cooldowns, hotkey, state.exam["round"])  # a round opened by an older release


def entries_of(state: State) -> dict:
    """The round's entries as the helpers above take them: hotkey -> (key, block, submission, commitment)."""
    return {hotkey: (key, block, Submission.parse(text), text)
            for hotkey, (key, block, text) in state.exam["entries"].items()}


def punish(state: State, hotkey: str, key: str, round_index: int, reason: str, contract) -> None:
    """A strike against the hotkey. A fault of the commitment itself (penalties.PERMANENT) is struck once, and the
    commitment is out until the hotkey commits something else; a runaway package is struck in every round it
    runs away in."""
    if reason in penalties.PERMANENT:
        if reason in state.struck.get(key, []):
            return
        state.struck.setdefault(key, []).append(reason)
    until = penalties.strike(state.strikes, state.cooldowns, hotkey, round_index, reason, contract)
    log.warning("strike against %s: %s", hotkey, penalties.EXPLAINED[reason])
    if until is not None:
        log.warning("%s is in cooldown: its new packages are evaluated again from round %d", hotkey, until)


def intact(kept: Path, package: Resolved) -> bool:
    try:
        return (all((kept / name).is_file() for name in REQUIRED)
                and sha256_file(kept / REQUIRED[1]) == package.sha256
                and sha256_file(kept / REQUIRED[0]) == package.config_sha256)
    except OSError:
        return False


def copy_package(hub, submission: Submission, package: Resolved, cache: Path, contract) -> Path:
    """This validator's own copy of a package, fetched and checked against the contract if it is not there yet.

    Everything is evaluated from these copies. They are made when a commitment is read, before its exam opens,
    so a repo that turns private or disappears afterwards changes nothing. Raises FetchError when the package
    cannot be fetched and AdapterError when it breaks the contract.
    """
    kept = cache / package.package
    if intact(kept, package):
        return kept
    staging = cache / f"{package.package}.tmp"
    try:
        shutil.rmtree(staging, ignore_errors=True)
        cache.mkdir(parents=True, exist_ok=True)
        require_room(cache, package)
        hub.download(submission, package, staging)
        check(staging, contract)
        shutil.rmtree(kept, ignore_errors=True)
        staging.replace(kept)
    except OSError as exc:
        raise FetchError(f"local error: {str(exc)[:200]}", local=True) from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return kept


def copy_found(gate, state: State, key: str, folder: Path, block: int, cache: Path) -> bool:
    """Check the package of a read commitment, copied to `folder`, for copies. A package found to be a copy takes
    part in no round from now on, and its files are not kept: this one, or one ranked after it that copies it and
    was read first. Returns whether this one is a copy. If the check itself fails, the package counts as read
    unchecked, and is checked from `folder` again in the next pass (round_step's read)."""
    for name in check_copies(gate, state, key, folder, block) or []:
        shutil.rmtree(cache / name, ignore_errors=True)
        for other, info in state.resolved.items():
            if info["package"] == name:
                state.read_at.pop(other, None)
                state.fail(other, refusal(state, name))
    return refusal(state, state.resolved[key]["package"]) is not None


def secure(hub, state: State, contract, key: str, cache: Path, gate=None, block: int = 0) -> str | None:
    """Make this validator's copy of a read commitment's package. Returns None when the copy is there, "fault" when
    the package breaks the contract, "copy" when it copies a package another hotkey committed earlier (with
    `gate`, checked once the copy is there; `block` is the chain's), and "later" when it could not be fetched
    this time."""
    package = state.resolved[key]["package"]
    submission = Submission.parse(state.resolved[key]["commitment"])
    what = f"{submission.repo}@{submission.revision[:12]}"
    if refusal(state, package) is not None:  # found before: not fetched again
        state.fail(key, refusal(state, package))
        return "copy"
    try:
        kept = copy_package(hub, submission, state.package(key), cache, contract)
    except AdapterError as exc:
        state.fail(key, f"package: {str(exc)[:300]}")
        log.warning("%s: scores nothing: %s", what, state.failures[key])
        return "fault"
    except FetchError as exc:
        log.warning("%s: no copy of the package yet (%s); trying again next pass", what, exc)
        return "later"
    if gate is not None and copy_found(gate, state, key, kept, block, cache):
        log.warning("%s: scores nothing: %s", what, state.failures[key])
        return "copy"
    return None


def examine_folder(engine, folder: Path | None, contract, exam, bar: float | None, whole: bool, sample) -> dict:
    """Run one adapter (None: the base model) on the exam: the qualifier, then the rest unless the package is more
    than contract.qualifier_gap below `bar` there and `whole` is not asked for. With `sample` (audit mode) only
    those documents are run. Returns {"scores", "full", "cut_off", "documents"}."""
    if sample is not None:
        scored, cut_off = examine(engine, folder, exam.subset(sample), contract)
        return {"scores": {d: r["score"] for d, r in scored.items()}, "full": False, "cut_off": cut_off,
                "documents": len(scored)}
    first = set(exam.qualifier)
    scored, cut_off = examine(engine, folder, exam.subset(first), contract)
    scores = {d: r["score"] for d, r in scored.items()}
    NOW.advance(len(scored))
    rest = [d for d in exam.documents if d.id not in first]
    mean = scoring.exam_mean(scores, exam.weights)
    whole = whole or bar is None or mean is None or mean >= bar - contract.qualifier_gap
    if whole and rest:
        scored, more = examine(engine, folder, rest, contract)
        scores.update({d: r["score"] for d, r in scored.items()})
        cut_off += more
    return {"scores": scores, "full": whole or not rest, "cut_off": cut_off, "documents": len(scores)}


def examine_package(engine, folder: Path | None, contract, exam, bar: float | None, whole: bool, sample) -> dict:
    """examine_folder's result plus "error" (why there are no scores, or None), "fault" (the penalties.py reason
    the package earns a strike for, or None) and "retry" (the failure may be this machine's: try again).
    EngineFailure and BenchmarkUnreadable pass through: neither is about the package."""
    nothing = {"scores": {}, "full": False, "cut_off": 0, "documents": 0}
    try:
        outcome = examine_folder(engine, folder, contract, exam, bar, whole, sample)
    except (EngineFailure, BenchmarkUnreadable):
        raise
    except AdapterRejected as exc:
        return {**nothing, "error": f"rejected: {str(exc)[:300]}", "fault": penalties.REJECTED, "retry": False}
    except Exception as exc:  # out of memory, a bug: nothing that proves the adapter at fault
        log.exception("an evaluation failed")
        return {**nothing, "error": f"evaluation failed: {str(exc)[:300]}", "fault": None, "retry": True}
    runaway = penalties.runaway(outcome["cut_off"], outcome["documents"], contract)
    return {**outcome, "error": None, "fault": penalties.RUNAWAY if runaway else None, "retry": False}


def examine_shown(kind: str, miner: str | None, engine, folder: Path | None, contract, exam, bar: float | None,
                  whole: bool, sample) -> dict:
    """examine_package, shown on the status heartbeat; the job there ends whatever happens. Its result goes out
    without the score: a round's scores are published in its report, and nowhere before its report time."""
    NOW.begin(kind, miner, len(exam.documents) if sample is None else len(sample))
    try:
        outcome = examine_package(engine, folder, contract, exam, bar, whole, sample)
    except Exception:
        NOW.end(None, False, False, 0)
        raise
    NOW.end(None, outcome["full"], outcome["error"] is None, outcome["documents"])
    return outcome


def run_exam(chain, hub, engine, contract, exam, rnd, state: State, files: RoundFiles, cache: Path, block: int,
             dry_run: bool, audit: bool, between=lambda: None) -> bool:
    """Evaluate every package of the round that has no outcome yet: the reference first, then the packages in the
    order of turn() below. Returns whether the round is complete. It is not while something is to be tried again,
    the reference is missing, or the report time came first. `between` reads new commitments; a validator that
    evaluates after the report time calls it after every evaluation."""
    # setdefault: a round opened by a release that did not count attempts yet is picked up all the same
    outcomes, attempts, current = state.exam["outcomes"], state.exam.setdefault("attempts", {}), entries_of(state)
    scores = files.scores(exam.round)  # what earlier passes of this round evaluated
    # A validator at work before the report time stops while the next package can still be finished before it, so
    # that its report's hash is on chain in time for the others to count it. How long a package takes is judged by
    # the longest so far in this pass. One that starts after the report time has no such time to keep, and
    # evaluates everything.
    in_time, longest = chain.time() < rnd.report, 0.0
    sample = None
    if audit:  # one random part of the exam for the whole round; the seed is this validator's secret
        size = max(2, round(len(exam.documents) * contract.audit_share))
        sample = exams.pick(exam.documents, exam.part, size, f"audit:{state.secret}:{exam.round}")

    def bar(ahead: set) -> float | None:
        """The best qualifier score among `ahead`: the reference and the packages ranked before the one at hand.
        A package ranked after it may have been evaluated first (the earlier one was tried again in a later
        pass), and is no bar for it: stopped at the qualifier, the earlier one would leave itself and everything
        measured against it with the qualifier as their only evidence."""
        means = [scoring.exam_mean({d: s[d] for d in exam.qualifier if d in s}, exam.weights)
                 for name, s in scores.items() if name in ahead]
        return max((m for m in means if m is not None), default=None)

    def note(name: str, outcome: dict) -> bool:
        """Keep an evaluation's outcome; False if it failed in a way worth another try in a later pass."""
        attempts[name] = attempts.get(name, 0) + 1
        if outcome["retry"] and attempts[name] < EVALUATION_ATTEMPTS:
            state.save()
            return False
        if outcome["error"] is None:
            files.save_scores(exam.round, name, outcome["scores"])
            scores[name] = outcome["scores"]
            if name != BASELINE:
                state.runs[name] = state.runs.get(name, 0) + 1
        mean = scoring.exam_mean(outcome["scores"], exam.weights)  # on the documents it ran; None without scores
        outcomes[name] = {**{k: outcome[k] for k in ("full", "cut_off", "documents", "error")},
                          "score": None if mean is None else round(mean, reports.DECIMALS)}
        state.save()
        return True

    if BASELINE not in outcomes:
        began = chain.time()
        try:
            folder = None
            if contract.baseline is not None:
                named = contract.baseline
                submission = Submission.of(named["repo"], named["revision"], named["sha256"], "")
                # Read from Hugging Face once; later rounds run from the kept copy, like every other package, so
                # an outage or the reference repo going private cannot cost a round.
                kept, package = state.exam.get("baseline_resolved"), None
                if kept and kept.get("named") == named:
                    remembered = Resolved(**{f.name: kept[f.name] for f in dataclasses.fields(Resolved)})
                    if intact(cache / remembered.package, remembered):
                        package = remembered
                if package is None:
                    package = hub.resolve(submission, "", max_weights_bytes(contract))
                folder = copy_package(hub, submission, package, cache, contract)
                state.exam["baseline_package"] = package.package
                state.exam["baseline_resolved"] = {"named": dict(named), **dataclasses.asdict(package)}
            outcome = examine_shown("baseline", None, engine, folder, contract, exam, None, True, sample)
        except (FetchError, AdapterError) as exc:
            log.error("the contract's baseline cannot be used: %s; the round waits for it", exc)
            return False
        except BenchmarkUnreadable as exc:
            log.error("the exam cannot be read: %s; a problem on this machine, retrying next pass", exc)
            return False
        if outcome["error"] is not None or not note(BASELINE, outcome):
            log.error("the contract's baseline cannot be evaluated: %s; the round waits for it", outcome["error"])
            return False
        log.info("the baseline scores %.4f on %d documents", scoring.exam_mean(scores[BASELINE], exam.weights) or 0.0,
                 outcome["documents"])
        longest = chain.time() - began

    order = queue(state, current)  # the ranking order
    names = [state.resolved[key]["package"] for _, key in order]
    bars = set(state.records) | set(state.exam.get("fronts", []))

    def turn(i: int) -> tuple:
        """When a package is evaluated. What the others are measured against comes first: records, ghosts and the
        fronts of the last ranking. Then the packages that have not had contract.evidence_rounds evaluations yet,
        then those that have; each group in ranking order. The order decides nothing but who is left out when a
        round does not fit into its time: packages that had their rounds and are neither a record nor a front,
        not the newest ones, which ranking order alone would leave out round after round."""
        hotkey, key = order[i]
        if key in state.ghosts or f"{hotkey}|{names[i]}" in bars:
            return 0, i
        return (1 if state.runs.get(names[i], 0) < contract.evidence_rounds else 2), i

    complete, downloads = True, []  # downloads: True a copy was there, False a fetch failed as an outage would
    for i in sorted(range(len(order)), key=turn):
        (hotkey, key), name = order[i], names[i]
        ghost, package = key in state.ghosts, state.package(key)
        before = {BASELINE, *names[:i]}  # what ranks before this package, whenever it was evaluated
        if name in outcomes or key in state.failures:
            continue  # evaluated already, perhaps for another hotkey's copy, or out of this round
        standing = ghost or f"{hotkey}|{name}" in state.records  # records always run, and run the whole exam
        if not standing and cooling(state, hotkey):
            continue  # its new packages sit this round out; a record it already holds is still scored
        began = chain.time()
        if in_time and began + longest >= rnd.report:
            log.warning("round %d: the report time is too near for another package; what is not evaluated yet is "
                        "left out", exam.round)
            state.exam["out_of_time"] = True
            return False
        submission = Submission.parse(state.resolved[key]["commitment"])
        what = f"{'a ghost of ' if ghost else ''}{submission.repo}@{submission.revision[:12]}"
        log.info("evaluating %s", what)
        try:  # the copy is there since the commitment was read; it is fetched again only if this machine lost it
            folder = copy_package(hub, submission, package, cache, contract)
            # Packages are there to evaluate, so a package that keeps failing to download can only be retried
            # until max_retry_blocks; it must not hold the round (and its report) back until the report time.
            state.downloads_ok = max(state.downloads_ok, block)
            downloads.append(True)
            outcome = examine_shown("exam", hotkey, engine, folder, contract, exam, bar(before), standing, sample)
        except (FetchError, AdapterError) as exc:
            lost = exc if isinstance(exc, FetchError) else FetchError(f"the kept copy is unusable: {exc}", local=True)
            failed(state, key, what, lost, block, contract, "download")
            if lost.transient and not lost.local:
                downloads.append(False)
            complete = complete and key in state.failures
            state.save()
            continue
        except BenchmarkUnreadable as exc:
            log.error("the exam cannot be read: %s; a problem on this machine, retrying next pass", exc)
            return False
        if outcome["fault"] and not standing:
            punish(state, hotkey, key, exam.round, outcome["fault"], contract)
            if outcome["fault"] in penalties.PERMANENT:
                state.fail(key, outcome["error"])  # out until the hotkey commits something else
        if not note(name, outcome):
            complete = False
            log.warning("%s: %s; trying again next pass", what, outcome["error"])
        elif outcome["error"] is None:
            log.info("%s scores %.4f on %d documents%s", what, scoring.exam_mean(outcome["scores"], exam.weights) or 0.0,
                     outcome["documents"], "" if outcome["full"] or audit else " (stopped at the qualifier)")
        else:
            log.info("%s scores nothing (%s)", what, outcome["error"])
        longest = max(longest, chain.time() - began)
        send_weights(chain, state, dry_run)  # an exam can take hours: the weights in force must not go stale
        if not in_time:
            # A validator that began in time is done by the report time and has half a round left to read what
            # was committed meanwhile; reading now would cost it time for the exam. One that began late may still
            # be evaluating at the next deadline, and what it has not copied by the next opening waits a round.
            between()
    if False in downloads and True not in downloads:
        # Only failing downloads this pass: an outage, or the one package left is broken. As in step(), a probe of a
        # package that downloaded before tells them apart, so a broken one cannot hold the report back for good.
        if hub_works(hub, state, contract, "download"):
            state.downloads_ok = max(state.downloads_ok, block)
        else:
            log.warning("every download failed this pass: treated as an outage")
            state.outage("download", block)
        state.save()
    return complete


def erases_exam(chain, contract, exam) -> int | None:
    """The later round whose exam this hotkey's commitment names, if committing now would erase it before that
    round's deadline; else None. A hotkey has one commitment: the owner's validator, running late, must not replace
    the next exam's anchor with a report hash that comes too late to count for anyone else anyway."""
    if contract.exam_anchor != "owner":
        return None
    mine = next((c for c in chain.commitments() if c.hotkey == chain.hotkey), None)
    named = exams.parse_commitment(mine.data) if mine is not None else None
    if named is not None and named[0] > exam.round and chain.time() <= rounds.at(contract, named[0]).deadline:
        return named[0]
    return None


def write_report(chain, state: State, contract, exam, files: RoundFiles, dry_run: bool) -> None:
    """Write this validator's report of the round and commit its hash on chain."""
    judged = judged_by(state, entries_of(state))
    body = reports.build(
        round_index=exam.round, exam_digest=exam.digest, contract_version=contract.version, hotkey=chain.hotkey,
        scores=files.scores(exam.round), outcomes=state.exam["outcomes"],
        entries={h: {"package": state.resolved[k]["package"], "block": state.first_block(h, k)}
                 for h, k in sorted(judged.items())},
        ledger=state.ledger, strikes=state.strikes, cooldowns=state.cooldowns)
    data = reports.encode(body)
    path = state.path.parent / "reports" / f"{exam.round}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    later = None if dry_run else erases_exam(chain, contract, exam)
    if later is not None:
        log.warning("round %d: the report's hash is not committed: it would replace the exam committed for round %d "
                    "before its deadline. The report counts for this validator only", exam.round, later)
    elif not dry_run:
        try:
            chain.commit(reports.commitment(exam.round, reports.digest(data)))
        except Exception as exc:  # for example the commitment space of this epoch is used up
            log.warning("committing the report's hash failed: %s; trying again next pass", str(exc)[:300])
            return
    state.exam["reported"] = reports.digest(data)
    state.save()
    log.info("round %d: report written (%d packages), hash %s", exam.round, len(body["scores"]),
             state.exam["reported"][:12])


def committed_reports(chain, state: State, exam, rnd) -> dict:
    """Who had a report's hash on chain by the report time: {"own_stake", "reports": {hotkey: [hash, stake]}}, for
    hotkeys with a validator permit or the owner's, with their stake at that block.

    Read from the chain once and kept with the round. Settling is tried again on every pass, for reports that are
    published late, and must not need the chain's state at a block that is hours old each time: a node that
    prunes old state would fail every one of those passes.
    """
    kept = state.exam.get("committed")
    if kept is None:
        block = chain.block_at(rnd.report)
        neurons = {n.hotkey: n for n in chain.neurons_at(block)}
        owner_uid = chain.owner_uid()
        mine = neurons.get(chain.hotkey)
        kept = {"own_stake": mine.stake if mine else 0.0, "reports": {}}
        for c in chain.commitments_at(block):
            named, neuron = reports.parse_commitment(c.data), neurons.get(c.hotkey)
            if (named is not None and named[0] == exam.round and c.hotkey != chain.hotkey and neuron is not None
                    and (neuron.validator_permit or neuron.uid == owner_uid)):
                kept["reports"][c.hotkey] = [named[1], neuron.stake]
        state.exam["committed"] = kept
        state.save()
    return kept


def gather(store, exam, committed: dict) -> list[tuple[str, float, dict]]:
    """(hotkey, stake, what is usable of its report) for the other validators' reports of the round: those in
    `committed` (committed_reports) that are published, match their hash and name that hotkey and this exam."""
    found = []
    for hotkey, (digest, stake) in sorted(committed["reports"].items()):
        data = store.fetch(exam.round, hotkey)
        usable = reports.decode(data, exam.round, exam.digest, hotkey) if data and reports.digest(data) == digest else None
        if usable is not None:
            found.append((hotkey, stake, usable))
    return found


def settle(chain, store, state: State, contract, exam, rnd, files: RoundFiles) -> bool:
    """Turn the published reports into the round's results, and the results of the last rounds into weights.
    Returns False when the round is settled already with the same reports; a report that turns up later settles
    it again."""
    committed = committed_reports(chain, state, exam, rnd)
    others = gather(store, exam, committed)
    used = [hotkey for hotkey, _, _ in others]
    if state.settled_round == exam.round and state.exam.get("settled_with") == used:
        return False
    own, own_stake = files.scores(exam.round), committed["own_stake"]
    results = reports.median([(own_stake, own), *((stake, body["scores"]) for _, stake, body in others)])
    disputed = reports.disputes(own, results, exam.weights, contract.dispute_tolerance)
    if disputed:
        log.warning("dispute: this validator's scores of %d packages differ from the round's results by up to %.4f; "
                    "it uses its own", len(disputed), max(disputed.values()))
        results = own
    state.exam["disputed"] = {package: round(d, 6) for package, d in disputed.items()}
    files.save_results(exam.round, results, exam.weights, {d.id: d.root or d.id for d in exam.documents})
    oldest = files.prune(contract.evidence_rounds)
    if oldest is not None:  # this validator's own reports of rounds that left the evidence window
        for old in (state.path.parent / "reports").glob("*.json"):
            if old.stem.isdigit() and int(old.stem) < oldest:
                old.unlink(missing_ok=True)
    log.info("round %d: results from %d report(s)", exam.round, 1 + len(others))

    current, uids = entries_of(state), {n.hotkey: n.uid for n in chain.neurons()}
    items = [(hotkey, key, False) for hotkey, key in judged_by(state, current).items()]
    items += [(state.resolved[key]["hotkey"], key, True) for key in state.ghosts]
    ranked, standing = [], set(state.exam.get("standing", []))
    for hotkey, key, ghost in items:
        info = state.resolved[key]
        if not results.get(info["package"]):
            continue  # not scored in this round: it is not ranked in it, and cannot stand in anyone's way
        if not ghost and f"{hotkey}|{info['package']}" not in standing and cooling(state, hotkey):
            # Its new package sat the round out. Scores for it may still exist through another hotkey's copy, but
            # the cooling hotkey is not ranked or paid for them; that copy stays, unpaid, as the bar.
            continue
        first = state.ghosts[key]["block"] if ghost else state.first_block(hotkey, key)
        owner = state.origin.get(info["sha256"])
        paid = hotkey in uids and owner is not None and owner[1] == hotkey  # copies of others' weights are not
        entry = weights.Ranked(f"{hotkey}|{info['package']}", hotkey, info["package"], first,
                               uids[hotkey] if paid else None)
        ranked.append((info["package"], owner[1] if owner else None, entry, None))
    ranked = [entry for _, _, entry, _ in own_first(ranked)]
    verdicts = weights.rank(ranked, BASELINE, files.history(contract.evidence_rounds), contract, standing)
    found = [v for v in verdicts if v.record]
    # A record this validator has not seen before: others may have. Their age for it counts only with half of the
    # reporting stake behind it, this validator's included, like a score: a report lists whatever marks its
    # validator likes, and one with little stake must not make a new record old.
    known = reports.ages([(own_stake, {}), *((stake, body["ledger"]) for _, stake, body in others)])
    for v in found:
        if v.entry.mark not in state.ledger:
            state.ledger[v.entry.mark] = int(known.get(v.entry.mark, exam.round))
    state.records, state.recent = sorted(v.entry.mark for v in found), []
    paid = without_owner(chain, weights.payout(
        [(v.entry.uid, v.credit, exam.round - state.ledger[v.entry.mark]) for v in found], contract))
    holders = {v.entry.uid: v.entry.hotkey for v in found if v.entry.uid is not None}
    if paid:  # with no paid record, the weights of the last round that paid one stay
        state.settled = {holders[uid]: w for uid, w in paid.items()}
    state.exam["verdicts"] = {
        v.entry.mark: {"record": v.record, "front": v.front, "documents": v.documents, "delta": v.delta,
                       "error": v.error if v.error is not None and math.isfinite(v.error) else None,
                       "credit": v.credit}
        for v in verdicts}
    state.exam["settled_with"] = used
    state.settled_round = exam.round
    state.save()
    log.info("round %d: %d record(s), %d of them paid", exam.round, len(found), len(paid))
    return True


def finish_previous(chain, source, store, state: State, contract, files: RoundFiles) -> None:
    """Settle the round this validator evaluated but was not running to settle (it was down at the settle time):
    its scores are evidence for the rounds to come. Its report is published now if it was not yet."""
    last = state.exam
    if not last.get("reported") or state.settled_round == last["round"]:
        return
    try:
        exam = source.load(last["round"], contract)
    except (exams.ExamNotReady, exams.ExamError) as exc:
        log.warning("round %d cannot be settled any more: %s", last["round"], exc)
        return
    if exam.digest != last["digest"]:
        log.warning("round %d cannot be settled any more: its exam changed", last["round"])
        return
    if not last["published"]:
        store.publish(exam.round, chain.hotkey, (state.path.parent / "reports" / f"{exam.round}.json").read_bytes())
        last["published"] = True
    settle(chain, store, state, contract, exam, rounds.at(contract, exam.round), files)


def send_weights(chain, state: State, dry_run: bool) -> dict[int, float]:
    """Set the weights of the last settled round, if there is one and the chain allows; returns them."""
    if not state.settled:
        return {}
    new = without_owner(chain, carried_over(state.settled, {n.hotkey: n.uid for n in chain.neurons()}))
    if not new:
        log.info("no record is paid to a registered hotkey; no weights set")
        return {}
    if dry_run:
        log.info("dry run; would set weights %s", new)
    elif chain.can_set_weights():
        before = NOW.set("setting_weights")
        try:
            chain.set_weights(new)
        except Exception as exc:  # a refused update must not stop the round; the next pass tries again
            log.warning("setting weights failed: %s", str(exc)[:300])
        else:
            state.weights = {str(uid): w for uid, w in new.items()}
            state.save()
            log.info("weights set: %s", new)
        NOW.set(before)
    return new


def round_step(chain, hub, engine, contract, netuid: int, source, store, state: State, dry_run: bool = False,
               audit: bool = False, gate=None) -> dict[int, float]:
    """One pass under contract-v2. `source` gives the exam of a round (exams.LocalExams), `store` holds published
    reports (reports.LocalReports), `gate` (duplicates.Gate) checks each package for copies once it is copied.
    Every step picks up where the last pass left it, so the validator can be stopped and started at any point of
    a round."""
    now, block = chain.time(), chain.block()
    rnd = rounds.of(contract, now)
    NOW.resume(rnd.index)
    files, cache = RoundFiles(state.path.parent / "rounds"), state.path.parent / "packages"
    latest = current_submissions(chain, {n.hotkey: n for n in chain.neurons()})
    reads, tried, faults = [], set(), []
    checked = set()  # commitments whose package the copy check saw in this pass: a failed check waits for the next

    def read() -> None:
        """Read new commitments, and keep a checked copy of each package: only then does a commitment count as read.
        Run at the start of every pass, and between the evaluations of a validator that is evaluating late
        (run_exam): what is committed meanwhile must still be copied before the next exam opens."""
        found, now = current_submissions(chain, {n.hotkey: n for n in chain.neurons()}), chain.block()
        read_new(hub, state, contract, now, found, reads, tried, faults)
        for key in [k for k in state.resolved if k not in state.read_at]:
            kept = secure(hub, state, contract, key, cache, gate, now)
            checked.add(key)
            if kept is None:
                state.read_at[key] = chain.time()  # when the copy was there, not when this pass began
                state.downloads_ok = max(state.downloads_ok, now)
            elif kept == "fault":
                faults.append(key)
                if key not in state.held.values() and key not in state.ghosts:
                    del state.resolved[key]
        if gate is not None:  # read but not checked for copies (read before this validator checked packages, or
            # when the check failed): checked from the kept copies, at most once a pass
            unchecked = [k for k in state.read_at if k not in checked
                         and k in state.resolved and state.resolved[k]["package"] not in state.prints]
            for key in sorted(unchecked, key=lambda k: (committed_at(state, k, now), k)):
                checked.add(key)
                kept = cache / state.resolved[key]["package"]
                if key in state.read_at and (kept / "adapter_model.safetensors").is_file():
                    copy_found(gate, state, key, kept, now, cache)
        for key in faults:
            punish(state, key.partition("|")[0], key, rnd.index, penalties.PACKAGE, contract)
        faults.clear()
        # A failure that was nobody's fault is not final: the commitment is read again in the next pass.
        state.failures = {k: v for k, v in state.failures.items() if k in state.resolved or state.struck.get(k)}

    if not state.exam:  # a new state has read nothing before this exam opened: let its first round count what it
        read()          # can read now, or a validator's first round would have no entries at all
        state.read_at = dict.fromkeys(state.read_at, rnd.opens - 1)
    elif state.exam["round"] != rnd.index:
        try:
            finish_previous(chain, source, store, state, contract, files)
        except Exception as exc:
            # Settling a past round reads the chain as it stood then, and the published reports. If that keeps
            # failing (a node that no longer holds that block, say), the new round must open all the same.
            state.exam["finish_attempts"] = state.exam.get("finish_attempts", 0) + 1
            state.save()
            if state.exam["finish_attempts"] < FINISH_ATTEMPTS:
                raise
            log.error("round %d cannot be settled any more: %s", state.exam["round"], str(exc)[:300])
    if state.exam.get("round") != rnd.index:
        open_round(chain, state, contract, rnd, latest, files, cache)
    read()  # reading goes on all day: what is read from here on takes part from the next round
    state.save()
    if False in reads and True not in reads:
        log.warning("every read failed this pass: treated as an outage")
        state.outage("read", block)

    try:
        exam = source.load(rnd.index, contract)
    except exams.ExamNotReady:
        log.info("round %d: no exam here yet; the last weights stay", rnd.index)
        NOW.set("waiting_for_exam")
        return send_weights(chain, state, dry_run)
    except exams.ExamError as exc:
        log.error("round %d: the exam is not usable: %s", rnd.index, exc)
        NOW.set("waiting_for_exam")
        return send_weights(chain, state, dry_run)
    if contract.exam_anchor == "owner":
        if "anchor" not in state.exam:  # a round opened by a release that did not read the anchor yet
            block_then = state.exam["block"]
            state.exam["anchor"] = exams.anchor(chain.commitments_at(block_then), chain.neurons_at(block_then),
                                                chain.owner_uid(), rnd.index)
            state.save()
        if state.exam["anchor"] != exam.digest:
            # Whoever can write to the exam folder, or to its copy on the way here, could swap the exam. Only the
            # one the owner's hotkey named on chain before the deadline is evaluated.
            if state.exam["anchor"] is None:
                log.error("round %d: the owner committed no exam for this round by the deadline; nothing is evaluated",
                          rnd.index)
            else:
                log.error("round %d: the exam here (%s) is not the one the owner committed (%s); nothing is evaluated",
                          rnd.index, exam.digest[:12], state.exam["anchor"][:12])
            NOW.set("waiting_for_exam" if state.exam["anchor"] is None else "error")
            return send_weights(chain, state, dry_run)
    if state.exam["digest"] != exam.digest:
        if state.exam["digest"] is not None:  # the exam's files changed under a round: start the round over
            log.warning("round %d: the exam changed; evaluating it again", rnd.index)
            for name, outcome in state.exam["outcomes"].items():  # thrown away: not a round the package has had
                if outcome["error"] is None and state.runs.get(name):
                    state.runs[name] -= 1
            files.clear(rnd.index)
            state.exam.update(outcomes={}, attempts={}, reported=None, published=False, settled_with=None,
                              out_of_time=False)
            if state.settled_round == rnd.index:
                state.settled_round = None
        state.exam["digest"] = exam.digest
        state.save()

    if NOW.state == "waiting_for_exam":
        NOW.set("idle")  # the exam is here
    if not state.exam["reported"]:
        complete = run_exam(chain, hub, engine, contract, exam, rnd, state, files, cache, block, dry_run, audit, read)
        state.save()
        now = chain.time()
        if BASELINE in state.exam["outcomes"] and (complete or state.exam.get("out_of_time") or now >= rnd.report):
            NOW.set("reporting")
            write_report(chain, state, contract, exam, files, dry_run)
            NOW.set("idle")
    if state.exam["reported"] and not state.exam["published"] and now >= rnd.report:
        store.publish(rnd.index, chain.hotkey, (state.path.parent / "reports" / f"{rnd.index}.json").read_bytes())
        state.exam["published"] = True
        state.save()
    if state.exam["published"] and now >= rnd.settle:
        try:
            settle(chain, store, state, contract, exam, rnd, files)
        except Exception:  # the next pass settles again; until then the weights in force must not go stale
            send_weights(chain, state, dry_run)
            raise
    return send_weights(chain, state, dry_run)


# ---------------------------------------------------------------------------------------------------------------
# contract-v1.2 (pecunia/weekly.py): a competition every week, of paid submissions, scored by this validator on
# documents it draws from its own hidden pool.
#
#   receipts   every paid commitment on the contract's channel is one pack, read from its receipt in chain order. A
#              hotkey's packs past submissions_per_day in a UTC day are refused, and so are copies of another
#              hotkey's earlier package: the same weights, or a copy duplicates.py finds once it is downloaded
#   exam       the base model first, then the week's packs in chain order, each on the week's exam. A pack that is
#              its hotkey's best so far is also run on the week's confirmation documents before its download is
#              deleted; nobody is shown those scores before the week settles
#   settle     once the week has closed and every pack in it is scored, or at the latest LATE_SECONDS after its settle
#              time without the packs not run by then, each hotkey counts with its best pack, by its
#              confirmation score. A best pack that copies an earlier package of another hotkey, or answers exactly
#              as one did, counts for nothing. Shares go to hotkeys beating the base model by more than the margin
#              and are set until the next week settles; if none does, the shares of the last week that paid stay
# ---------------------------------------------------------------------------------------------------------------

RECEIPT_BLOCKS = 600  # blocks of receipts read in one call to the chain; what was read is saved after each
WEEKS_KEPT = 3        # weeks the state keeps: the open one, the one settling and the last settled
RETRY_SECONDS = 300   # a pack that has to wait is tried again this long after, in the same pass or the next
LATE_SECONDS = 43200  # a week settles at the latest this long after its settle time, without the packs not run yet


def require_past_blocks(chain, contract) -> None:
    """contract-v1.2 reads submissions from the receipts of past blocks: from the start of the week under way, and
    from where it stopped after a stop. Stop now, with a clear message, if the node no longer holds the state of a
    block a week old, as a pruned node does not."""
    old = max(1, chain.block() - contract.round_seconds // chains.BLOCK_SECONDS)
    try:
        chain.paid_commitments(old, old, contract.submission_channel)
    except Exception as exc:
        raise SystemExit(f"{contract.version} reads paid submissions from the events of past blocks, and the chain "
                         f"node cannot serve block {old}, a week old ({str(exc)[:200]}). Use an archive node, which "
                         "keeps the state of every block: --chain-endpoint (and --check-endpoint, if set)") from None


def in_order(pack: dict) -> tuple[int, int]:
    return pack["block"], pack["event"]


def week_record(chain, state: State, contract, pool: list, netuid: int, week: int) -> dict:
    """The record of `week`, made when first needed: its documents are drawn then, and kept by id. The draw is
    seeded with the hash of the last block at or before the week's start, so nobody knows them before."""
    record = state.weeks.get(str(week))
    if record is None:
        salt = chain.block_hash(chain.block_at(weekly.week_start(contract, week)))
        exam, confirm = weekly.draw(contract, pool, netuid, week, salt)
        record = state.weeks[str(week)] = {"exam": [d.id for d in exam], "confirm": [d.id for d in confirm],
                                           "fingerprint": None, "base": None, "packs": {}, "settled": None}
        log.info("week %d (from %s): %d exam and %d confirmation documents drawn", week,
                 rounds.utc(weekly.week_start(contract, week)), len(exam), len(confirm))
    return record


def add_pack(contract, record_of, receipt: chains.PaidCommitment) -> None:
    """Queue the pack a receipt paid for in the week of its block. Past its hotkey's paid submissions of that UTC
    day it is refused, and a commitment that names no package scores nothing; both still count as paid. A receipt
    for less than the fee is no submission."""
    if receipt.tao < contract.submission_fee:
        log.info("a commitment of %s paid %d rao, less than the fee: not a submission", receipt.hotkey, receipt.tao)
        return
    when = receipt.time
    week = weekly.week_of(contract, when)
    record = record_of(week)
    key = f"{receipt.block}-{receipt.event}"
    if record is None or key in record["packs"] or record["settled"] is not None:
        return  # before this validator's first week, read already, or (never: weeks settle once read) too late
    day = weekly.day_of(when)
    used = sum(1 for p in record["packs"].values() if p["hotkey"] == receipt.hotkey and p["day"] == day)
    pack = {"block": receipt.block, "event": receipt.event, "seq": receipt.seq, "hotkey": receipt.hotkey,
            "coldkey": receipt.coldkey, "tao": receipt.tao, "time": when, "day": day, "commitment": receipt.data,
            "status": "queued", "refused": None, "error": None}
    if used >= contract.submissions_per_day:
        pack.update(status="refused", refused="over_daily_limit")
        log.warning("%s paid for submission %d of a day that allows %d: refused, and not refunded", receipt.hotkey,
                    used + 1, contract.submissions_per_day)
        NOW.refused(receipt.hotkey, "over_daily_limit", pack=(receipt.block, receipt.event))
    elif Submission.parse(receipt.data) is None:
        fail(pack, "the commitment does not name a package")
        log.warning("%s paid for a commitment that names no package: it scores nothing", receipt.hotkey)
    else:
        log.info("week %d: %s queued %s", week, receipt.hotkey, receipt.data)
    record["packs"][key] = pack


def read_receipts(chain, contract, state: State, record_of) -> None:
    """Read the receipts of the blocks not read yet, up to the newest finalized one, and queue their packs. A first
    start reads from the start of the week under way."""
    head = chain.finalized()
    if state.receipts_upto is None:
        state.receipts_upto = chain.block_at(weekly.week_start(contract, weekly.week_of(contract, chain.time()))) - 1
    behind = head - state.receipts_upto
    if behind > RECEIPT_BLOCKS:
        log.info("reading the receipts of %d blocks, %d to %d: a call to the chain for each block", behind,
                 state.receipts_upto + 1, head)
    while state.receipts_upto < head:
        end = min(head, state.receipts_upto + RECEIPT_BLOCKS)
        for receipt in chain.paid_commitments(state.receipts_upto + 1, end, contract.submission_channel):
            add_pack(contract, record_of, receipt)
        state.receipts_upto = end
        state.save()
        if behind > RECEIPT_BLOCKS:
            log.info("receipts read up to block %d (%d to go)", end, head - end)


def paid_today(state: State, now: int) -> dict:
    """hotkey -> the paid submissions it made in the UTC day of `now`, refused ones included."""
    day, counts = weekly.day_of(now), {}
    for record in state.weeks.values():
        for pack in record["packs"].values():
            if pack["day"] == day:
                counts[pack["hotkey"]] = counts.get(pack["hotkey"], 0) + 1
    return counts


def week_documents(contract, netuid: int, record: dict, documents: dict) -> tuple[list, list]:
    """A week's exam and confirmation documents from the pool. If their files or the contract changed since the
    week's scores were worked out, those scores are thrown away and worked out again."""
    try:
        exam, confirm = [documents[i] for i in record["exam"]], [documents[i] for i in record["confirm"]]
    except KeyError as exc:
        raise ValueError(f"document {exc} of the week is no longer in the pool: put it back, or the week cannot be "
                         "scored") from None
    weekly.check_documents(contract, exam)
    weekly.check_documents(contract, confirm)
    inputs = fingerprint(contract, netuid, exam + confirm)
    if record["fingerprint"] not in (None, inputs):
        log.warning("the week's documents or the contract changed: every score of the week is worked out again")
        record["base"] = None
        for pack in record["packs"].values():
            if pack["status"] == "scored":
                pack.update(status="queued", exam=None, score=None, confirm=None, confirmed=None)
    record["fingerprint"] = inputs
    return exam, confirm


def run_base(engine, contract, record: dict, exam: list, confirm: list) -> None:
    """Score the base model on the week's exam, then on its confirmation documents."""
    NOW.begin("baseline", None, len(exam), [weekly.tier_of(d.entry) for d in exam])
    scored = score_week(engine, None, exam, contract)
    NOW.end(weekly.mean_score(scored), True, True, scores=[d["score"] for d in scored])
    NOW.begin("confirm", None, len(confirm))
    hidden = score_week(engine, None, confirm, contract)
    NOW.end(None, True, True, shown=False)
    record["base"] = {"exam": scored, "score": weekly.mean_score(scored), "confirm": hidden,
                      "confirmed": weekly.mean_score(hidden)}
    log.info("base model: %.4f on the exam, %.4f on the confirmation documents", record["base"]["score"],
             record["base"]["confirmed"])


def original_of(state: State, pack: dict) -> str | None:
    """The hotkey whose earlier package this pack's copies: the first to commit the same weights, or the hotkey
    duplicates.py found it copies. None if it copies nobody's."""
    found = pack.get("package")
    if found is None:
        return None
    owner = state.origin.get(found["sha256"])
    if owner is not None and owner[1] != pack["hotkey"]:
        return owner[1]
    return copied_from(state, found["package"])


def fail(pack: dict, error: str) -> None:
    """A pack that scores nothing, for good: noted with why, and shown in the heartbeat as a "failed" result."""
    pack.update(status="failed", error=error)
    NOW.refused(pack["hotkey"], "failed", pack=in_order(pack))


def refuse_copy(pack: dict, original: str) -> None:
    pack.update(status="refused", refused="copy", copy_of=original)
    log.warning("a pack of %s copies a package %s committed earlier: it scores nothing", pack["hotkey"], original)
    NOW.refused(pack["hotkey"], "copy", original, pack=in_order(pack))


def hub_down(hub, contract, state: State) -> bool:
    """Whether Hugging Face itself seems down: a package read before cannot be read again now, for a reason that may
    pass. Nothing to read again, or answers that tell nothing (a repo since deleted), are no sign of it."""
    tried = 0
    for week in sorted(state.weeks, key=int, reverse=True):
        for pack in reversed(list(state.weeks[week]["packs"].values())):
            if "package" not in pack or "since" in pack:
                continue
            if tried == 3:
                return False
            tried += 1
            try:
                hub.resolve(Submission.parse(pack["commitment"]), pack["hotkey"], max_weights_bytes(contract))
            except FetchError as exc:
                if exc.transient and not exc.local:
                    return True
            except Exception:  # an answer that tells nothing
                pass
            else:
                return False
    return False


def fetch_failed(hub, contract, state: State, pack: dict, what: str, exc: FetchError, block: int) -> bool:
    """A pack that could not be read or downloaded. One that may yet work (Hugging Face failing, a repo not public
    yet) is tried again in later passes, until it has failed for max_retry_blocks while Hugging Face works for
    others; a problem on this machine always is. Returns whether the pack is decided: then it scores nothing."""
    if exc.local:
        log.warning("%s: %s; a problem on this machine, trying again next pass", what, exc)
        return False
    if exc.transient or exc.unreadable:
        since = pack.setdefault("since", block)
        if block - since < contract.max_retry_blocks:
            log.warning("%s: %s; trying again next pass", what, exc)
            return False
        if hub_down(hub, contract, state):
            pack["since"] = block  # an outage blames nobody: the pack's time starts again
            log.warning("%s: %s; Hugging Face itself seems down, trying again next pass", what, exc)
            return False
        fail(pack, f"Hugging Face kept failing for {block - since} blocks: {str(exc)[:200]}")
    else:
        fail(pack, str(exc)[:300])
    log.warning("%s: scores nothing: %s", what, pack["error"])
    return True


def week_copies(gate, state: State, record: dict, name: str, folder: Path, hotkey: str, block: int) -> bool:
    """duplicates.Gate's check of a downloaded package, by its receipt's block. Packages of the week already scored
    that it shows to be copies are refused. Returns False if the check failed and is to be run again next pass;
    after CHECK_ATTEMPTS failures the package goes on unchecked."""
    try:
        found = gate.check(state.prints, state.copies, name, folder, hotkey, block)
    except Exception:
        tries = gate.failures[name] = gate.failures.get(name, 0) + 1
        if tries < CHECK_ATTEMPTS:
            log.exception("the copy check of package %s failed (try %d of %d); it is tried again next pass",
                          name[:12], tries, CHECK_ATTEMPTS)
            return False
        log.exception("the copy check of package %s failed %d times; it goes on unchecked", name[:12], tries)
        state.prints.setdefault(name, [block, hotkey])
        return True
    gate.failures.pop(name, None)
    for other in found:
        for pack in record["packs"].values():
            if pack.get("package", {}).get("package") == other and pack["status"] == "scored":
                refuse_copy(pack, copied_from(state, other))
    return True


def run_pack(chain, hub, engine, contract, state: State, record: dict, key: str, exam: list, confirm: list,
             work_dir: Path, gate) -> bool:
    """Read, fetch and score one queued pack. Returns False if it is to wait: its grace period is not over, or
    something failed that may pass."""
    pack = record["packs"][key]
    hotkey, submission = pack["hotkey"], Submission.parse(pack["commitment"])
    what, block = f"{submission.repo}@{submission.revision[:12]} of {hotkey}", chain.block()
    if "package" not in pack:
        if block - pack["block"] < contract.publish_grace_blocks:
            return False
        try:
            found = hub.resolve(submission, hotkey, max_weights_bytes(contract))
        except FetchError as exc:
            return fetch_failed(hub, contract, state, pack, what, exc, block)
        except Exception as exc:  # whatever went wrong, one pack must not stop the pass
            log.exception("reading %s failed", what)
            fail(pack, f"unexpected error: {str(exc)[:300]}")
            return True
        pack.pop("since", None)
        pack["package"] = dataclasses.asdict(found)
        owner = state.origin.get(found.sha256)
        if owner is None or (pack["block"], hotkey) < tuple(owner):
            state.origin[found.sha256] = [pack["block"], hotkey]
    name = pack["package"]["package"]
    original = original_of(state, pack)
    if original is not None:
        refuse_copy(pack, original)
        return True
    for other in record["packs"].values():  # the same package of the same hotkey, scored already this week
        if (other is not pack and other["hotkey"] == hotkey and other["status"] == "scored"
                and other["package"]["package"] == name):
            pack.update({k: other[k] for k in ("exam", "score", "confirm", "confirmed")}, status="scored")
            log.info("%s: the same package as an earlier pack of it, %.4f", what, pack["score"])
            # Its result is that pack's, shown again under this one. Nothing ran: documents=0 leaves the pace alone.
            NOW.begin("exam", hotkey, len(exam), [weekly.tier_of(d.entry) for d in exam], pack=in_order(pack))
            NOW.end(pack["score"], True, True, documents=0, scores=[d["score"] for d in pack["exam"]],
                    base=[d["score"] for d in record["base"]["exam"]])
            return True
    best = max((p["score"] for p in record["packs"].values()
                if p is not pack and p["hotkey"] == hotkey and p["status"] == "scored"), default=None)
    package = Resolved(**pack["package"])
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=work_dir)
    except OSError as exc:
        log.warning("%s: local error %s; trying again next pass", what, str(exc)[:200])
        return False
    with scratch:
        try:
            require_room(Path(scratch.name), package)
            folder = hub.download(submission, package, Path(scratch.name) / "adapter")
        except FetchError as exc:
            return fetch_failed(hub, contract, state, pack, what, exc, block)
        pack.pop("since", None)
        try:
            check(folder, contract)
        except AdapterError as exc:
            fail(pack, f"package: {str(exc)[:300]}")
            log.warning("%s: scores nothing: %s", what, pack["error"])
            return True
        except OSError as exc:
            log.warning("%s: local error %s; trying again next pass", what, str(exc)[:200])
            return False
        if gate is not None:
            if not week_copies(gate, state, record, name, folder, hotkey, pack["block"]):
                return False
            original = original_of(state, pack)
            if original is not None:
                refuse_copy(pack, original)
                return True
        if record["base"] is None:  # the week's first pack to run: the base model runs first, on the same documents
            run_base(engine, contract, record, exam, confirm)
            state.save()
        shown = True  # the exam's result is shown; the confirmation's, failed or not, is not
        NOW.begin("exam", hotkey, len(exam), [weekly.tier_of(d.entry) for d in exam], pack=in_order(pack))
        try:
            scored = score_week(engine, folder, exam, contract)
            NOW.end(weekly.mean_score(scored), True, True, scores=[d["score"] for d in scored],
                    base=[d["score"] for d in record["base"]["exam"]])
            hidden = None
            if best is None or weekly.mean_score(scored) > best:  # its best so far: confirmed now, while it is here
                shown = False
                NOW.begin("confirm", hotkey, len(confirm), pack=in_order(pack))
                hidden = score_week(engine, folder, confirm, contract)
                NOW.end(None, True, True, shown=False)
        except EngineFailure:
            raise
        except BenchmarkUnreadable as exc:
            NOW.end(None, False, False, shown=shown)
            log.warning("%s: the benchmark could not be read: %s; trying again next pass", what, str(exc)[:200])
            return False
        except AdapterRejected as exc:  # the engine could not load it: the adapter's fault, and final
            NOW.end(None, False, False, shown=shown)
            fail(pack, f"evaluation failed: {str(exc)[:300]}")
            log.warning("%s: scores nothing: %s", what, pack["error"])
            return True
        except Exception as exc:  # out of memory, a bug: nothing that proves the adapter at fault
            NOW.end(None, False, False, shown=shown)
            log.exception("evaluating %s failed", what)
            pack["attempts"] = pack.get("attempts", 0) + 1
            if pack["attempts"] < EVALUATION_ATTEMPTS:
                return False
            fail(pack, f"evaluation failed: {str(exc)[:300]}")
            return True
    pack.update(status="scored", exam=scored, score=weekly.mean_score(scored), confirm=hidden,
                confirmed=None if hidden is None else weekly.mean_score(hidden))
    log.info("%s scores %.4f%s", what, pack["score"], "" if hidden is None else ", its best so far: confirmed")
    return True


def first_of(state: State, pack: dict) -> tuple[int, int, int]:
    """Where a pack stands among the earlier ones: from the block its hotkey first committed its weights in (a package
    submitted again keeps its first place), then by its own place on chain."""
    owner = state.origin.get(pack["package"]["sha256"]) if pack.get("package") else None
    first = owner[0] if owner is not None and owner[1] == pack["hotkey"] else pack["block"]
    return first, pack["block"], pack["event"]


def settle_week(contract, state: State, week: int, record: dict) -> None:
    """Work out the shares of a week that is over and fully scored, and make them the weights to set. If no hotkey
    beats the base model by the margin, the shares of the last week that paid stay."""
    packs = sorted(record["packs"].values(), key=in_order)
    for pack in packs:  # copies found after they were scored
        original = original_of(state, pack) if pack["status"] == "scored" else None
        if original is not None:
            refuse_copy(pack, original)
    scored = [p for p in packs if p["status"] == "scored"]  # what each best pack is compared with, fixed beforehand
    base, entries = record["base"], {}
    for hotkey in sorted({p["hotkey"] for p in scored}):
        # A pack is confirmed as it is scored if it beats its hotkey's packs scored before it, so the best confirmed
        # pack is the hotkey's best, unless a better one was refused as a copy after it was scored.
        mine = [p for p in scored if p["hotkey"] == hotkey and p["confirm"] is not None]
        if not mine:
            continue
        top = max(p["score"] for p in mine)
        best = next(p for p in mine if p["score"] == top)
        twin = next((p for p in scored if p["hotkey"] != hotkey and first_of(state, p) < first_of(state, best)
                     and weekly.same_answers(best["exam"] + best["confirm"], p["exam"] + (p["confirm"] or []),
                                             base["exam"] + base["confirm"])), None)
        if twin is not None:
            log.warning("week %d: the best pack of %s answers exactly as an earlier pack of %s", week, hotkey,
                        twin["hotkey"])
            refuse_copy(best, twin["hotkey"])
            continue
        best["entry"], entries[hotkey] = True, best["confirmed"]
    shares = weekly.shares(contract, entries, base["confirmed"]) if entries else {}
    record["settled"] = {"entries": entries, "base": base["confirmed"] if base else None, "shares": shares}
    if shares:
        state.settled = shares
        log.info("week %d settled: shares %s", week, {h: round(s, 4) for h, s in shares.items()})
    else:
        log.info("week %d settled: no hotkey beats the base model by the margin; the last shares stay", week)
    state.settled_round = week


def settle_due(chain, contract, state: State) -> None:
    """Settle, in order, the weeks that closed before the last block whose receipts were read and have no pack left
    to score. A week waits for the packs it queued until LATE_SECONDS after its settle time; those not run by then
    score nothing, and what they paid is not refunded, so a queue longer than the validator can run holds a week
    back that long at most."""
    read = weekly.week_of(contract, chain.timestamp(state.receipts_upto))
    for week in sorted(state.weeks, key=int):
        record = state.weeks[week]
        if record["settled"] is not None:
            continue
        if int(week) >= read:
            return
        queued = [p for p in record["packs"].values() if p["status"] == "queued"]
        if queued:
            if chain.time() < weekly.settle_time(contract, int(week)) + LATE_SECONDS:
                return
            for pack in queued:
                fail(pack, "not run before the week had to settle")
            log.warning("week %s: %d packs were not run before it had to settle; they score nothing", week,
                        len(queued))
        if chain.time() > weekly.settle_time(contract, int(week)):
            log.warning("week %s settles after its settle time, %s", week,
                        rounds.utc(weekly.settle_time(contract, int(week))))
        settle_week(contract, state, int(week), record)
        state.save()


def week_step(chain, hub, engine, contract, netuid: int, pool: list, state: State, work_dir: Path,
              dry_run: bool = False, gate=None) -> dict[int, float]:
    """One pass of contract-v1.2. Before each pack: read new receipts, settle the weeks that are due and set the
    weights of the last one settled. Then score the first queued pack in chain order; the pass ends when none is
    left to try. A pack that has to wait is tried again RETRY_SECONDS later. With `gate` (duplicates.Gate) every
    package is checked for copies once it is downloaded."""
    NOW.resume(weekly.week_of(contract, chain.time()))
    documents = {d.id: d for d in pool}

    def record_of(week: int) -> dict | None:
        if state.weeks and week < min(map(int, state.weeks)):
            return None  # before the first week this validator read in full
        return week_record(chain, state, contract, pool, netuid, week)

    record_of(weekly.week_of(contract, chain.time()))
    waiting: dict = {}  # (week, key) -> when a pack was set aside in this pass
    while True:
        read_receipts(chain, contract, state, record_of)
        settle_due(chain, contract, state)
        weights = send_weights(chain, state, dry_run)
        NOW.set(round_index=weekly.week_of(contract, chain.time()))
        NOW.week(state.settled_round, paid_today(state, chain.time()))
        now = time.monotonic()
        queued = sorted(((pack, week, key) for week, record in state.weeks.items() if record["settled"] is None
                         for key, pack in record["packs"].items() if pack["status"] == "queued"
                         and ((week, key) not in waiting or now - waiting[(week, key)] >= RETRY_SECONDS)),
                        key=lambda item: in_order(item[0]))
        if not queued:
            break
        _, week, key = queued[0]
        record = state.weeks[week]
        exam, confirm = week_documents(contract, netuid, record, documents)
        NOW.set(round_index=int(week))
        if not run_pack(chain, hub, engine, contract, state, record, key, exam, confirm, work_dir, gate):
            waiting[(week, key)] = time.monotonic()
        state.save()
    for week in sorted(state.weeks, key=int)[:-WEEKS_KEPT]:
        if state.weeks[week]["settled"] is not None:
            del state.weeks[week]
    state.save()
    return weights


def check_pool(pool: list) -> None:
    """Stop if the pool is empty or page or OCR files are missing; warn about documents without OCR."""
    if not pool:
        raise SystemExit("the benchmark has no annotated documents: nothing could be scored")
    missing, without = benchmark.inspect_pool(pool)
    if missing:
        raise SystemExit(f"{len(missing)} page or OCR files of the benchmark are missing, for example {missing[0]}")
    if without:
        log.warning("%d of %d documents have no OCR text; run scripts/preprocess_ocr.py on the pool", without, len(pool))


def echo_engine(pool: list) -> EchoEngine:
    """Answers with the ground truth for any adapter and with nothing for the base model: dry runs only."""
    answers = {d.id: json.dumps(d.gt, default=float) for d in pool}
    return EchoEngine(lambda adapter, request: answers[request.document_id] if adapter is not None else "{}")


class EchoExams(exams.LocalExams):
    """Exams from a folder that also teach an echo engine their answers: contract-v2 dry runs without a model."""

    def __init__(self, root: Path):
        super().__init__(root)
        self.answers: dict = {}
        self.engine = EchoEngine(lambda adapter, request: self.answers.get(request.document_id, "{}")
                                 if adapter is not None else "{}")

    def load(self, round_index: int, contract):
        exam = super().load(round_index, contract)
        self.answers.update({d.id: json.dumps(d.gt, default=float) for d in exam.documents})
        return exam


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contract", default=str(contracts.DEFAULT_PATH))
    parser.add_argument("--netuid", type=int, help="subnet id (default: the contract's)")
    parser.add_argument("--network", help="finney, test or local (default: the contract's)")
    parser.add_argument("--chain-endpoint", help="ws:// or wss:// address of a node of that network (default: the network's)")
    parser.add_argument("--wallet.name", dest="wallet_name", default="default")
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    parser.add_argument("--wallet.path", dest="wallet_path", default="~/.bittensor/wallets")
    parser.add_argument("--benchmark", nargs="+",
                        help="contract-v1.1 and contract-v1.2: manifest .jsonl files of the hidden pool")
    parser.add_argument("--exams", help="contract-v2: folder with one exam per round, <round>/exam.json")
    parser.add_argument("--reports", help="contract-v2: folder of published reports (default: <state-dir>/published)")
    parser.add_argument("--audit", action="store_true",
                        help="contract-v2: run a random part of each exam and check the round's results with it")
    parser.add_argument("--model-dir", help="local copy of the contract's base model at its pinned revision")
    parser.add_argument("--state-dir", help="default: ~/.pecunia/validator/<network>-<netuid>, with -dry-run for trials")
    parser.add_argument("--interval", type=int, default=300, help="seconds between passes")
    parser.add_argument("--once", action="store_true", help="run one pass and exit")
    parser.add_argument("--dry-run", action="store_true", help="evaluate, but do not set weights")
    parser.add_argument("--fake-chain", help="JSON file standing in for the chain")
    parser.add_argument("--local-hub", help="folder standing in for Hugging Face")
    parser.add_argument("--echo-engine", action="store_true", help="answer from the ground truth instead of a model")
    parser.add_argument("--signer", help="Unix socket of a signer process (neurons/signer.py) that holds the hotkey; "
                                         "the validator then opens no wallet file")
    parser.add_argument("--check-endpoint", help="ws:// or wss:// address of a second node: contract-v2 rounds "
                                                 "and contract-v1.2 receipts use the chain's past only where both "
                                                 "nodes agree on it")
    parser.add_argument("--status-url", default=os.environ.get("PECUNIA_STATUS_URL"),
                        help="send a status heartbeat signed by the hotkey to this address (https recommended: "
                             "it is signed, not encrypted) every 30 seconds: the "
                             "state, the evaluation under way and the last result (default: $PECUNIA_STATUS_URL; "
                             "unset: none is sent)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.umask(0o077)  # what the validator writes is its own: state, scores, package copies, reports before publishing
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        log.warning("running as root: a flaw in the engine or a library reading miners' files would own the machine; "
                    "run the validator as its own user (docs/validator-guide.md, Security)")

    contract = contracts.load(args.contract)
    try:
        check_versions(contract)
    except ValueError as exc:
        parser.error(str(exc))
    netuid = args.netuid if args.netuid is not None else contract.netuid
    if netuid is None:
        parser.error("--netuid is required until contract.json names the subnet")
    by_rounds = isinstance(contract, contracts.ContractV2)
    by_weeks = isinstance(contract, contracts.WeeklyContract)
    if by_rounds and not args.exams:
        parser.error(f"{contract.version} needs --exams: the folder the round's exams are in")
    if not by_rounds and not args.benchmark:
        parser.error(f"{contract.version} needs --benchmark: the manifests of the hidden pool")
    if not args.echo_engine and not args.model_dir:
        parser.error("--model-dir is required (or --echo-engine for a dry run)")
    if (args.echo_engine or args.local_hub) and not (args.fake_chain or args.dry_run):
        parser.error("--echo-engine and --local-hub are for dry runs: add --fake-chain or --dry-run")
    network = "fake" if args.fake_chain else args.network or contract.network
    trial = "-dry-run" if (args.dry_run or args.echo_engine or args.local_hub) and not args.fake_chain else ""
    kind = "-rounds" if by_rounds else "-weeks" if by_weeks else ""  # each contract keeps its state in its own folder
    state_dir = Path(args.state_dir or f"~/.pecunia/validator/{network}-{netuid}{kind}{trial}").expanduser()
    state_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(state_dir, 0o700)
    try:
        state = State(state_dir / "state.json", f"{network}/{netuid}")
    except StateMismatch as exc:
        parser.error(str(exc))
    if by_rounds and state.round is not None:
        parser.error(f"{state_dir} holds the state of a contract-v1 validator: use another --state-dir")
    if not by_rounds and state.exam:
        parser.error(f"{state_dir} holds the state of a contract-v2 validator: use another --state-dir")
    if by_weeks and state.round is not None:
        parser.error(f"{state_dir} holds the state of a contract-v1.1 validator: use another --state-dir")
    if not by_weeks and (state.weeks or state.receipts_upto is not None):
        parser.error(f"{state_dir} holds the state of a contract-v1.2 validator: use another --state-dir")
    if by_rounds and state.exam.get("season", season_of(contract)) != season_of(contract):
        parser.error(f"{state_dir} holds the state for {state.exam['season']}; a new base model is a new season: "
                     "use another --state-dir")
    if by_rounds:
        pool, source = [], EchoExams(Path(args.exams)) if args.echo_engine else exams.LocalExams(Path(args.exams))
        store = reports.LocalReports(Path(args.reports) if args.reports else state_dir / "published")
        log.info("exams: %s; contract %s; scorer files %s", args.exams, contract.version, scoring.contract_hashes())
    else:
        pool = benchmark.load_pool(args.benchmark)
        check_pool(pool)
        if by_weeks:
            try:  # every week draws the same number of documents of each tier from the pool
                weekly.draw(contract, pool, netuid, 0)
            except ValueError as exc:
                parser.error(str(exc))
        log.info("benchmark: %d documents; contract %s; scorer files %s", len(pool), contract.version,
                 scoring.contract_hashes())

    try:  # the copy check needs numpy, which the validator's dependencies include
        from pecunia import duplicates
    except ImportError as exc:
        parser.error(f"the copy check cannot run ({exc}): install the validator's dependencies")
    gate = duplicates.Gate(state_dir / "sketches", contract, state.secret)

    client = signers.Client(Path(args.signer)) if args.signer else None
    try:
        address = client.call("hotkey") if client else None
    except signers.SignerError as exc:
        parser.error(str(exc))
    if args.fake_chain:
        chain = chains.FakeChain(Path(args.fake_chain), **({"hotkey": address} if address else {}))
    elif client:
        chain = chains.BittensorChain(network, netuid, None, None, None, args.chain_endpoint, hotkey_address=address)
    else:
        chain = chains.BittensorChain(network, netuid, args.wallet_name, args.wallet_hotkey, args.wallet_path,
                                      args.chain_endpoint)
    if args.check_endpoint:
        if args.fake_chain:
            parser.error("--check-endpoint needs a real network")
        chain = chains.CheckedChain(chain, chains.BittensorChain(network, netuid, None, None, None, args.check_endpoint,
                                                                 hotkey_address=chain.hotkey))
    if client:
        chain = signers.SignedChain(chain, client)
        log.info("signing through %s for %s; no wallet is opened here", args.signer, chain.hotkey)
    if by_weeks:
        require_past_blocks(chain, contract)
    if args.status_url:
        try:
            beat = statuses.Heartbeat(args.status_url, NOW, chain.hotkey, __version__, chain.sign_status)
        except ValueError as exc:
            parser.error(str(exc))
        beat.start()
        log.info("a status heartbeat goes to %s every %d seconds", statuses.host(args.status_url),
                 statuses.INTERVAL)
    hub = LocalHub(Path(args.local_hub)) if args.local_hub else HfHub()
    if args.echo_engine:
        engine = source.engine if by_rounds else echo_engine(pool)
    else:
        if contract.base_revision:  # every file the engine loads must be the pinned revision's, hashed
            try:
                hashed = model_files.verify(Path(args.model_dir), contract.base_model, contract.base_revision,
                                            state_dir / "model-files.json")
            except model_files.ModelFilesError as exc:
                parser.error(str(exc))
            log.info("base model %s@%s checked (%d files hashed now)", contract.base_model, contract.base_revision[:12],
                     hashed)
        engine = VLLMEngine(contract, Path(args.model_dir))

    while True:
        try:
            if by_rounds:
                round_step(chain, hub, engine, contract, netuid, source, store, state, args.dry_run, args.audit,
                           gate)
            elif by_weeks:
                week_step(chain, hub, engine, contract, netuid, pool, state, state_dir / "tmp", args.dry_run, gate)
            else:
                step(chain, hub, engine, contract, netuid, pool, state, state_dir / "tmp", args.dry_run, gate)
        except EngineFailure:
            log.exception("the inference engine failed; exiting so the process manager restarts the validator")
            return 1
        except Exception:
            log.exception("validator pass failed")
            NOW.set("error")
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
