"""Pecunia validator: read every miner's committed adapter, score it on the round's documents, and set weights.

The contract file decides how. Under the weekly contract (contract.json) a competition runs every week, from the
contract's first week on: a submission is a paid commitment, scored by each validator on documents it draws from a
hidden benchmark on its own disk, and each hotkey is paid for its best submission of the week (see "The weekly
contract" further down). While the contract sets no first week the competition is closed: the validator reads no
submission and settles no week. The contract names the network and subnet:

  python neurons/validator.py --wallet.name validator --wallet.hotkey default \
      --benchmark '/data/hidden/manifests/*.jsonl' --exam-file <exam file> --model-dir /models/Qwen3-VL-8B-Instruct

The exam file is the subnet owner's, given to validators with the hidden pool: what a week's exam is made of.
--benchmark takes manifest files, or patterns in quotes that the validator expands itself. Under the weekly contract
the pool is read again whenever one of its manifest files is added, removed or changed, so a pool updated between
weeks needs no restart. A week is drawn from --benchmark only; --past names the manifests of documents of weeks
already drawn that are no longer in --benchmark: they are looked up to score those weeks, and never drawn.

Under contract-v1.1 (contract-v1.1.json, described below) one validator scores adapters on a hidden
benchmark in rounds of blocks, the same command with --contract contract-v1.1.json.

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
--state-dir/state.json (under contract-v1.1 aggregate scores only; under the weekly contract also the per-document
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
import glob
import hashlib
import json
import logging
import os
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runs from a checkout without installing

from pecunia import benchmark, chain as chains, contract as contracts, prompt, scoring, weights  # noqa: E402
from pecunia import model_files, signer as signers  # noqa: E402
from pecunia import __version__, status as statuses, weekly  # noqa: E402
from pecunia.adapter import AdapterError, check, max_weights_bytes, sha256_file  # noqa: E402
from pecunia.commitment import Submission  # noqa: E402
from pecunia.evaluation import check_versions, evaluate, score_week  # noqa: E402
from pecunia.hub import FetchError, HfHub, LocalHub, Resolved  # noqa: E402
from pecunia.inference import AdapterRejected, BenchmarkUnreadable, EchoEngine, EngineFailure, VLLMEngine  # noqa: E402

log = logging.getLogger("pecunia.validator")
BASE = "base-model"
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
        self.settled_round = data.get("settled_round")  # the last week settled (the weekly contract)
        self.prints = data.get("prints", {})          # package -> [commitment block, hotkey], once checked for copies
        self.copies = data.get("copies", {})          # package -> the earlier package it copies, and how much of it
        # The weekly contract only. Per-document results of the weeks kept are in it: keep it private.
        self.weeks = data.get("weeks", {})            # week -> its documents, the base model's results and its packs
        self.receipts_upto = data.get("receipts_upto")  # the last block whose receipts were read
        self.secret = data.get("secret") or secrets.token_hex(16)  # seeds what only this validator may predict

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        # Private: the state names what this validator knows, and its secret seeds what nobody else may predict.
        # Created unreadable for others, not narrowed afterwards.
        fields = ("chain", "round", "fingerprint", "results", "failures", "retries", "evaluated", "attempts", "reads_ok",
                  "downloads_ok", "late", "resolved", "held", "first_seen", "origin", "ghosts", "records", "recent",
                  "settled", "weights", "settled_round", "prints", "copies", "weeks", "receipts_upto", "secret")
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


def failed(state: State, key: str, what: str, exc: FetchError, block: int, contract, stage: str) -> None:
    """Record a failure to read ("read") or download ("download") a submission: retried later if it may pass,
    else it scores nothing this round. Problems on this machine are always retried, and a repo not readable
    when first read is tried again every pass and counts from when it is read."""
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
    log.warning("%s: scores nothing this round: %s", what, state.failures[key])


def resolve(hub, state: State, contract, block: int, hotkey: str, key: str, committed: int,
            submission: Submission, commitment: str) -> bool | None:
    """Read one commitment. Returns True if it was read, False if it failed in a way an outage could explain,
    None otherwise."""
    what = f"{submission.repo}@{submission.revision[:12]}"
    try:
        found = hub.resolve(submission, hotkey, max_weights_bytes(contract))
    except FetchError as exc:
        failed(state, key, what, exc, block, contract, "read")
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
        if stage == "download" and info["package"] not in state.results:
            continue  # not fetched in this round: its repo may be gone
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


def read_new(hub, state: State, contract, block: int, current: dict, outcomes: list, tried: set) -> None:
    """Read every commitment past its grace period that is not read yet, nor failed this round, nor tried
    already in this pass: failures are retried once per pass."""
    for hotkey, (key, committed, submission, commitment) in sorted(current.items(), key=lambda i: (i[1][1], i[0])):
        if (key not in state.resolved and key not in state.failures and key not in tried
                and block - committed >= contract.publish_grace_blocks):
            tried.add(key)
            outcomes.append(resolve(hub, state, contract, block, hotkey, key, committed, submission, commitment))


def track(state: State, current: dict, block: int) -> None:
    """Follow the package each hotkey holds. A record whose hotkey stops holding it (a new package, a new
    commitment that scores nothing this round, or leaving) becomes a ghost; a ghost its hotkey holds again
    is revived; a ghost whose time no other hotkey holds a package or a ghost from is dropped. First blocks
    are then forgotten for packages neither held nor ghosted."""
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
    while True:  # dropping a ghost can leave another without a rival from its time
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
    state.first_seen = {k: b for k, b in state.first_seen.items() if k in live}
    keep = {entry[0] for entry in current.values()} | set(state.held.values()) | set(state.ghosts)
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
    would earn as miners is shared out among the other uids in proportion to their weights."""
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
        NOW.end(None, True, True)  # the base model's score is never shown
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
# The weekly contract (pecunia/weekly.py): a competition every week, of paid submissions, scored by this validator on
# documents it draws from its own hidden pool, from the contract's first week on.
#
#   opening    while the contract sets no first week the competition is closed: no receipt is read and no week is
#              drawn or settled. A receipt paid before the first week starts is no submission, and the first week
#              settled is the contract's first week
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
#   pool       a week is drawn from --benchmark's documents, and a week already drawn finds its documents in
#              --benchmark or --past. Both are read again when their files change; a pool that changed but cannot be
#              used draws no new week until it can be (Pool)
# ---------------------------------------------------------------------------------------------------------------

RECEIPT_BLOCKS = 600  # blocks of receipts read in one call to the chain; what was read is saved after each
WEEKS_KEPT = 3        # weeks the state keeps: the open one, the one settling and the last settled
RETRY_SECONDS = 300   # a pack that has to wait is tried again this long after, in the same pass or the next
LATE_SECONDS = 43200  # a week settles at the latest this long after its settle time, without the packs not run yet


def send_weights(chain, state: State, dry_run: bool) -> dict[int, float]:
    """Set the weights of the last settled week, if there is one and the chain allows; returns them."""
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


def require_past_blocks(chain, contract) -> None:
    """The weekly contract reads submissions from the receipts of past blocks: from the start of the week under way, and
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


class Pool:
    """The hidden pool on disk, as the weekly contract reads it: the documents a week may be drawn from (--benchmark)
    and, to be looked up only, those of weeks already drawn that are no longer among them (--past). Each list holds
    manifest files or patterns, which are expanded here, so that a file added later is read too. When a file of
    either list is added, removed or changed, the pool is read again at the next pass and checked as at start-up. A
    week already drawn keeps its documents, found in either list; a new week is drawn from --benchmark only. A pool
    that changed but cannot be used is not taken, and is read again at every pass until it can be: weeks already
    drawn go on with the documents read before, and no new week is drawn until then."""

    def __init__(self, manifests: list, past: list = ()):
        self.lists = (list(manifests), list(past))
        self.contract, self.netuid, self.problem = None, 0, None
        self.stamp = self._stamp()
        self.current, self.past = benchmark.load_pools(*self._files())
        self.documents = {d.id: d for d in (*self.current, *self.past)}

    @classmethod
    def of(cls, documents: list) -> Pool:
        """Documents already read, and never read again (contract-v1.1, and tests)."""
        pool = cls.__new__(cls)
        pool.lists, pool.contract, pool.netuid, pool.problem = ((), ()), None, 0, None
        pool.stamp = pool._stamp()
        pool.current, pool.past, pool.documents = list(documents), [], {d.id: d for d in documents}
        return pool

    def check(self, contract, netuid: int) -> None:
        """From now on, a reading of the pool is taken only if it can fill a week of `contract` on `netuid`."""
        self.contract, self.netuid = contract, netuid

    def _files(self) -> tuple[list[str], list[str]]:
        return tuple([found for name in names
                      for found in (sorted(glob.glob(name)) if any(c in name for c in "*?[") else [name])]
                     for names in self.lists)

    def _stamp(self) -> tuple:
        """Every file of both lists with its size and time of change: the pool is read again when this changes."""
        stamp = []
        for files in self._files():
            for name in files:
                try:
                    info = os.stat(name)
                    stamp.append((name, info.st_size, info.st_mtime_ns))
                except OSError:
                    stamp.append((name, None, None))
            stamp.append(None)  # where a list ends
        return tuple(stamp)

    def refresh(self) -> None:
        """Read the pool again if a file of it was added, removed or changed since it was last read, or if the last
        reading could not be used: what it lacked may have come since."""
        stamp = self._stamp()
        if stamp == self.stamp and self.problem is None:
            return
        self.stamp = stamp
        try:
            current, past = benchmark.load_pools(*self._files())
            problem = pool_problem(current)
            if problem:
                raise ValueError(problem)
            if self.contract is not None:
                weekly.draw(self.contract, current, self.netuid, 0)  # names what it is short of
        except Exception as exc:  # unreadable, a document in both lists, files missing, too few for a week
            problem = f"{type(exc).__name__}: {str(exc)[:300]}"
            if problem != self.problem:  # said once, not at every pass
                log.error("the pool on disk changed but cannot be used: %s. Weeks already drawn go on with the "
                          "documents read before; it is read again at every pass, and no new week is drawn until it "
                          "can be used", problem)
            self.problem = problem
            return
        self.current, self.past, self.problem = current, past, None
        self.documents = {d.id: d for d in (*current, *past)}
        log.info("the pool changed on disk and was read again: %d documents to draw from, %d of weeks already drawn",
                 len(current), len(past))

    def draw_week(self, contract, netuid: int, week: int, salt: str) -> tuple[list, list]:
        """weekly.draw from --benchmark's documents; refused while the pool on disk cannot be used."""
        if self.problem:
            raise ValueError(f"week {week} is not drawn: the pool on disk changed and cannot be used ({self.problem})")
        return weekly.draw(contract, self.current, netuid, week, salt)


def week_salt(chain, contract, week: int) -> str:
    """What seeds a week's draw: the hash of the last block at or before the week's start."""
    return chain.block_hash(chain.block_at(weekly.week_start(contract, week)))


def week_record(chain, state: State, contract, pool: Pool, netuid: int, week: int) -> dict:
    """The record of `week`, made when first needed: its documents are drawn then, and kept by id. The draw is
    seeded with the hash of the last block at or before the week's start, so nobody knows them before."""
    record = state.weeks.get(str(week))
    if record is None:
        exam, confirm = pool.draw_week(contract, netuid, week, week_salt(chain, contract, week))
        record = state.weeks[str(week)] = {"exam": [d.id for d in exam], "confirm": [d.id for d in confirm],
                                           "fingerprint": None, "base": None, "packs": {}, "settled": None}
        log.info("week %d (from %s): %d exam and %d confirmation documents drawn", week,
                 weekly.utc(weekly.week_start(contract, week)), len(exam), len(confirm))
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
        return  # before the competition's or this validator's first week, read already, or (never) settled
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
    """Read the receipts of the blocks not read yet, up to the newest finalized one, and queue their packs. Nothing is
    read while the competition is closed; a first start reads from the start of the week under way, once the
    competition is open (in its first week, from that week's start)."""
    if contract.first_week is None:
        return  # closed: nothing paid now is a submission
    if state.receipts_upto is None:
        week = weekly.week_of(contract, chain.time())
        if not weekly.is_open(contract, week):
            return  # not open yet: what is paid before the first week starts is no submission
        state.receipts_upto = chain.block_at(weekly.week_start(contract, week)) - 1
    head = chain.finalized()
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


def week_documents(contract, netuid: int, record: dict, documents: dict, draw=None) -> tuple[list, list]:
    """A week's exam and confirmation documents from the pool. If they are not a week of the contract (it changed
    since they were drawn), `draw()` draws the week's documents again under it. If their files or the contract
    changed since the week's scores were worked out, those scores are thrown away and worked out again."""
    try:
        exam, confirm = [documents[i] for i in record["exam"]], [documents[i] for i in record["confirm"]]
    except KeyError as exc:
        raise ValueError(f"document {exc} of the week is no longer in the pool: put it back, or the week cannot be "
                         "scored") from None
    try:
        weekly.check_week(contract, exam, confirm)
    except ValueError as exc:
        if draw is None:
            raise
        exam, confirm = draw()
        record["exam"], record["confirm"] = [d.id for d in exam], [d.id for d in confirm]
        log.warning("%s: the week's documents are drawn again", exc)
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
    NOW.begin("baseline", None, len(exam))
    scored = score_week(engine, None, exam, contract)
    NOW.end(None, True, True)  # the base model's score is never shown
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
            NOW.begin("exam", hotkey, len(exam), pack=in_order(pack))
            NOW.end(pack["score"], True, True, documents=0)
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
        NOW.begin("exam", hotkey, len(exam), pack=in_order(pack))
        try:
            scored = score_week(engine, folder, exam, contract)
            NOW.end(weekly.mean_score(scored), True, True)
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
    back that long at most. A week before the competition's first is never settled."""
    if state.receipts_upto is None:
        return  # nothing read yet: the competition is closed, or not open yet
    read = weekly.week_of(contract, chain.timestamp(state.receipts_upto))
    for week in sorted(state.weeks, key=int):
        record = state.weeks[week]
        if record["settled"] is not None or not weekly.is_open(contract, int(week)):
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
                        weekly.utc(weekly.settle_time(contract, int(week))))
        settle_week(contract, state, int(week), record)
        state.save()


def week_step(chain, hub, engine, contract, netuid: int, pool, state: State, work_dir: Path,
              dry_run: bool = False, gate=None) -> dict[int, float]:
    """One pass of the weekly contract. Before each pack: read the pool again if it changed on disk, read new
    receipts, settle the weeks that are due and set the weights of the last one settled. Then score the first queued
    pack in chain order; the pass ends when none is left to try. A pack that has to wait is tried again RETRY_SECONDS
    later. `pool` is a Pool, or a list of documents that is never read again. With `gate` (duplicates.Gate) every
    package is checked for copies once it is downloaded."""
    NOW.resume(weekly.week_of(contract, chain.time()))
    pool = pool if isinstance(pool, Pool) else Pool.of(pool)
    pool.refresh()

    def record_of(week: int) -> dict | None:
        if not weekly.is_open(contract, week):
            return None  # the competition is closed, or the week is before its first: nothing paid in it counts
        if state.weeks and week < min(map(int, state.weeks)):
            return None  # before the first week this validator read in full
        return week_record(chain, state, contract, pool, netuid, week)

    record_of(weekly.week_of(contract, chain.time()))
    waiting: dict = {}  # (week, key) -> when a pack was set aside in this pass
    while True:
        pool.refresh()
        read_receipts(chain, contract, state, record_of)
        settle_due(chain, contract, state)
        weights = send_weights(chain, state, dry_run)
        NOW.set(round_index=weekly.week_of(contract, chain.time()))
        NOW.week(state.settled_round, paid_today(state, chain.time()), contract.submissions_per_day)
        now = time.monotonic()
        queued = sorted(((pack, week, key) for week, record in state.weeks.items() if record["settled"] is None
                         for key, pack in record["packs"].items() if pack["status"] == "queued"
                         and ((week, key) not in waiting or now - waiting[(week, key)] >= RETRY_SECONDS)),
                        key=lambda item: in_order(item[0]))
        if not queued:
            break
        _, week, key = queued[0]
        record = state.weeks[week]
        exam, confirm = week_documents(contract, netuid, record, pool.documents, lambda: pool.draw_week(
            contract, netuid, int(week), week_salt(chain, contract, int(week))))
        NOW.set(round_index=int(week))
        if not run_pack(chain, hub, engine, contract, state, record, key, exam, confirm, work_dir, gate):
            waiting[(week, key)] = time.monotonic()
        state.save()
    for week in sorted(state.weeks, key=int)[:-WEEKS_KEPT]:
        if state.weeks[week]["settled"] is not None:
            del state.weeks[week]
    state.save()
    return weights


def pool_problem(pool: list) -> str | None:
    """Why the pool cannot be scored (it is empty, or page or OCR files are missing), or None."""
    if not pool:
        return "the benchmark has no annotated documents: nothing could be scored"
    missing, _ = benchmark.inspect_pool(pool)
    if missing:
        return f"{len(missing)} page or OCR files of the benchmark are missing, for example {missing[0]}"
    return None


def check_pool(pool: list) -> None:
    """Stop if the pool is empty or page or OCR files are missing; warn about documents without OCR."""
    problem = pool_problem(pool)
    if problem:
        raise SystemExit(problem)
    _, without = benchmark.inspect_pool(pool)
    if without:
        log.warning("%d of %d documents have no OCR text: the pool lists no OCR file for them", without, len(pool))


def echo_engine(pool) -> EchoEngine:
    """Answers with the ground truth for any adapter and with nothing for the base model: dry runs only. `pool` is a
    Pool, whose documents are looked up as it is read again, or a list of documents."""
    pool = pool if isinstance(pool, Pool) else Pool.of(pool)
    return EchoEngine(lambda adapter, request: json.dumps(pool.documents[request.document_id].gt, default=float)
                      if adapter is not None else "{}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contract", default=str(contracts.DEFAULT_PATH))
    parser.add_argument("--netuid", type=int, help="subnet id (default: the contract's)")
    parser.add_argument("--network", help="finney, test or local (default: the contract's)")
    parser.add_argument("--chain-endpoint", help="ws:// or wss:// address of a node of that network (default: the network's)")
    parser.add_argument("--wallet.name", dest="wallet_name", default="default")
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    parser.add_argument("--wallet.path", dest="wallet_path", default="~/.bittensor/wallets")
    parser.add_argument("--benchmark", nargs="+", required=True,
                        help="manifest .jsonl files of the hidden pool, or patterns in quotes, which the validator "
                             "expands itself so that files added later are read too")
    parser.add_argument("--past", nargs="+", default=[],
                        help="the weekly contract: manifest files, or patterns in quotes, of documents of weeks "
                             "already drawn that are no longer in --benchmark; looked up to score those weeks, never "
                             "drawn")
    parser.add_argument("--exam-file", help="the weekly contract (required): the subnet owner's exam file, given "
                                            "with the hidden pool, that says what a week's exam is made of")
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
    parser.add_argument("--check-endpoint", help="ws:// or wss:// address of a second node: the weekly contract's "
                                                 "receipts use the chain's past only where both nodes agree on it")
    parser.add_argument("--status-url", default=os.environ.get("PECUNIA_STATUS_URL"),
                        help="send a status heartbeat signed by the hotkey to this address (https recommended: "
                             "it is signed, not encrypted) every 30 seconds: the "
                             "state, the evaluation under way and the last result (default: $PECUNIA_STATUS_URL; "
                             "unset: none is sent)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.umask(0o077)  # what the validator writes is its own: state, scores, package copies
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        log.warning("running as root: a flaw in the engine or a library reading miners' files would own the machine; "
                    "run the validator as its own user (docs/validator-guide.md, Security)")

    try:
        contract = contracts.load(args.contract)
        check_versions(contract)
    except (OSError, ValueError) as exc:
        parser.error(f"the contract cannot be used: {exc}")
    if args.fake_chain:  # no network: the fake chain's file is the whole chain
        network, netuid = "fake", args.netuid if args.netuid is not None else contract.netuid
        if netuid is None:
            parser.error("--netuid is required: the contract names no subnet")
    else:
        try:
            network, netuid = contracts.subnet(contract, args.netuid, args.network)
        except ValueError as exc:
            parser.error(str(exc))
    by_weeks = isinstance(contract, contracts.WeeklyContract)
    if by_weeks and not args.exam_file:
        parser.error(f"--exam-file is required: under {contract.version} what a week's exam is made of is in the "
                     "subnet owner's exam file, which comes with the hidden pool")
    if not by_weeks and args.exam_file:
        parser.error(f"--exam-file is for the weekly contract: {contract.version} has none")
    if not by_weeks and args.past:
        parser.error(f"--past is for the weekly contract: {contract.version} has no weeks")
    if by_weeks:
        try:
            contract = contracts.with_exam(contract, args.exam_file)
        except (OSError, ValueError) as exc:
            parser.error(f"the exam file cannot be used: {exc}")
    if not args.echo_engine and not args.model_dir:
        parser.error("--model-dir is required (or --echo-engine for a dry run)")
    if (args.echo_engine or args.local_hub) and not (args.fake_chain or args.dry_run):
        parser.error("--echo-engine and --local-hub are for dry runs: add --fake-chain or --dry-run")
    trial = "-dry-run" if (args.dry_run or args.echo_engine or args.local_hub) and not args.fake_chain else ""
    kind = "-weeks" if by_weeks else ""  # each contract keeps its state in its own folder
    state_dir = Path(args.state_dir or f"~/.pecunia/validator/{network}-{netuid}{kind}{trial}").expanduser()
    state_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(state_dir, 0o700)
    try:
        state = State(state_dir / "state.json", f"{network}/{netuid}")
    except StateMismatch as exc:
        parser.error(str(exc))
    if by_weeks and state.round is not None:
        parser.error(f"{state_dir} holds the state of a contract-v1.1 validator: use another --state-dir")
    if not by_weeks and (state.weeks or state.receipts_upto is not None):
        parser.error(f"{state_dir} holds the state of a weekly-contract validator: use another --state-dir")
    if by_weeks and any(not weekly.is_open(contract, int(week)) for week in state.weeks):
        parser.error(f"{state_dir} holds weeks the competition of {contract.version} does not open (its first week "
                     f"is {contract.first_week}): use another --state-dir")
    try:
        pool = Pool(args.benchmark, args.past)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"the hidden pool cannot be read: {exc}")
    check_pool(pool.current)
    if by_weeks:
        try:  # the pool must hold the documents every week draws
            weekly.draw(contract, pool.current, netuid, 0)
        except ValueError as exc:
            parser.error(str(exc))
        pool.check(contract, netuid)
    log.info("benchmark: %d documents; contract %s; scorer files %s", len(pool.current), contract.version,
             scoring.contract_hashes())
    if pool.past:
        log.info("past documents: %d, looked up for the weeks already drawn, never drawn", len(pool.past))
    if by_weeks and contract.first_week is None:
        log.warning("the competition is closed: %s sets no first week, so no submission is read and no week "
                    "settles", contract.version)
    elif by_weeks:
        log.info("the competition's first week is %d, from %s", contract.first_week, weekly.utc(weekly.opens(contract)))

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
        engine = echo_engine(pool)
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
            if by_weeks:
                week_step(chain, hub, engine, contract, netuid, pool, state, state_dir / "tmp", args.dry_run, gate)
            else:
                step(chain, hub, engine, contract, netuid, pool.current, state, state_dir / "tmp", args.dry_run, gate)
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
