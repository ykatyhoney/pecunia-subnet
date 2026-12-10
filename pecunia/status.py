"""A validator's status heartbeat: what it is doing, signed by its hotkey and sent to a status service.

A validator started with --status-url (or PECUNIA_STATUS_URL) sends one every INTERVAL seconds, and soon after
its state changes; without it, nothing is sent. A heartbeat says what the validator is doing and on which round,
which evaluation is under way (whose submission, how many of its documents are done, when it should end) and how
the last one ended. It is made of fixed words, integers and hotkeys only: `check` refuses anything else, so no
file name, log line or error text can leave the machine in one.

The signature (sr25519, by the hotkey) covers PREFIX + canonical(body), so it cannot stand for anything but a
heartbeat. The body is sent as JSON with the signature added:

  {"v": 1, "hotkey", "ts", "round", "state", "version",
   "job": {"kind", "miner", "documents_done", "documents_total", "started_at", "eta_at"},       while one runs
   "last_result": {"round", "kind", "miner", "score_micro", "full", "ok", "finished_at"},     once one ended
   "signature": "0x..."}

Times are unix seconds, and a score is sent in millionths (0 to 1,000,000). `miner` is a hotkey, or null for
the base model or the contract's reference. A package refused before it was evaluated ends with "refused"
added to last_result: "copy", with "copy_of", the hotkey whose earlier package it copies.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)

PREFIX = "pecunia-status-v1:"
INTERVAL = 30          # seconds between two heartbeats while nothing changes
QUIET = 2              # seconds at least between two heartbeats
TIMEOUT = 10           # seconds one heartbeat may take
MAX_BYTES = 40 << 10   # the most one heartbeat may weigh, signature included
STATES = ("idle", "waiting_for_exam", "evaluating", "confirming", "reporting", "setting_weights", "error")
KINDS = ("exam", "confirm", "baseline")
MAX_DOCUMENTS = 100_000
FIELDS = {"v", "hotkey", "ts", "round", "state", "version", "job", "last_result"}
REQUIRED = {"v", "hotkey", "ts", "round", "state", "version"}
JOB = {"kind", "miner", "documents_done", "documents_total", "started_at", "eta_at"}
RESULT = {"round", "kind", "miner", "score_micro", "full", "ok", "finished_at"}
REFUSED = ("copy",)   # why a package was not evaluated: last_result["refused"]
_VERSION = re.compile(r"[0-9]{1,6}(\.[0-9]{1,6}){0,3}")
_BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def canonical(value) -> str:
    """The text that is signed: keys sorted at every level, no spaces, other than ASCII left as it is."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def message(body: dict) -> bytes:
    """The bytes a heartbeat's signature covers."""
    return (PREFIX + canonical(body)).encode("utf-8")


def is_ss58(text) -> bool:
    """Whether `text` is the SS58 address of a 32-byte key, with a checksum that holds."""
    if not isinstance(text, str) or not 40 <= len(text) <= 50 or any(c not in _BASE58 for c in text):
        return False
    number = 0
    for c in text:
        number = number * 58 + _BASE58.index(c)
    raw = b"\0" * (len(text) - len(text.lstrip("1"))) + number.to_bytes((number.bit_length() + 7) // 8, "big")
    if not ((len(raw) == 35 and raw[0] < 64) or (len(raw) == 36 and 64 <= raw[0] < 128)):
        return False
    return hashlib.blake2b(b"SS58PRE" + raw[:-2], digest_size=64).digest()[:2] == raw[-2:]


def _number(value, high: int) -> bool:
    return type(value) is int and 0 <= value <= high


def _moment(value) -> bool:
    return _number(value, 1 << 40)


def _miner(value) -> bool:
    return value is None or is_ss58(value)


def check(body) -> bool:
    """Whether `body` (a heartbeat without its signature) holds exactly the allowed fields, each of its type and
    range. Nothing else is signed or sent."""
    if not isinstance(body, dict) or not REQUIRED <= set(body) <= FIELDS:
        return False
    if not (_number(body["v"], 1) and body["v"] == 1 and is_ss58(body["hotkey"]) and _moment(body["ts"])
            and _moment(body["round"]) and isinstance(body["state"], str) and body["state"] in STATES
            and isinstance(body["version"], str) and _VERSION.fullmatch(body["version"])):
        return False
    job = body.get("job")
    if job is not None and not (
            isinstance(job, dict) and set(job) == JOB and isinstance(job["kind"], str) and job["kind"] in KINDS
            and _miner(job["miner"]) and _number(job["documents_done"], MAX_DOCUMENTS)
            and _number(job["documents_total"], MAX_DOCUMENTS) and _moment(job["started_at"])
            and (job["eta_at"] is None or _moment(job["eta_at"]))):
        return False
    last = body.get("last_result")
    if last is not None and not (
            isinstance(last, dict) and RESULT <= set(last) <= RESULT | {"refused", "copy_of"} and _moment(last["round"])
            and isinstance(last["kind"], str)
            and last["kind"] in KINDS and _miner(last["miner"])
            and (last["score_micro"] is None or _number(last["score_micro"], 1_000_000))
            and type(last["full"]) is bool and type(last["ok"]) is bool and _moment(last["finished_at"])
            and ("refused" not in last or (isinstance(last["refused"], str) and last["refused"] in REFUSED))
            and ("copy_of" not in last or (last.get("refused") == "copy" and is_ss58(last["copy_of"])))):
        return False
    return True


class Status:
    """What the validator is doing now. The validator's thread changes it; the heartbeat's thread reads it."""

    def __init__(self, clock=time.time):
        self._lock, self._clock = threading.Lock(), clock
        self.changed = threading.Event()  # set on every change of state, so the next heartbeat goes out soon
        self.round, self.state, self.job, self.last = 0, "idle", None, None
        self._pace: float | None = None   # seconds per document of the last evaluation that ended well

    def set(self, state: str | None = None, round_index: int | None = None) -> str:
        """Note the state (one of STATES) and the round; returns the state it replaces. Any state but evaluating
        and confirming ends the evaluation under way, if one is."""
        if state is not None and state not in STATES:
            raise ValueError(f"unknown state {state!r}")
        with self._lock:
            before = self.state
            if round_index is not None:
                self.round = int(round_index)
            if state is not None and state != before:
                self.state = state
                if state not in ("evaluating", "confirming"):
                    self.job = None
                self.changed.set()
        return before

    def resume(self, round_index: int) -> None:
        """A new pass, on `round_index`: an error noted in the last pass is over."""
        self.set("idle" if self.state == "error" else None, round_index)

    def begin(self, kind: str, miner: str | None, documents: int) -> None:
        """An evaluation starts: of `miner`'s submission (None: the base model or the reference) on `documents`."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        with self._lock:
            started = int(self._clock())
            self.job = {"kind": kind, "miner": miner, "documents_done": 0, "documents_total": int(documents),
                        "started_at": started,
                        "eta_at": None if self._pace is None else started + round(self._pace * documents)}
            self.state = "confirming" if kind == "confirm" else "evaluating"
            self.changed.set()

    def advance(self, documents: int) -> None:
        """`documents` more of the evaluation under way are done: its end is estimated from its own pace."""
        with self._lock:
            job = self.job
            if job is None:
                return
            job["documents_done"] = min(job["documents_total"], job["documents_done"] + int(documents))
            spent = int(self._clock()) - job["started_at"]
            if job["documents_done"] and spent > 0:
                job["eta_at"] = job["started_at"] + round(spent * job["documents_total"] / job["documents_done"])
            self.changed.set()

    def end(self, score: float | None, full: bool, ok: bool, documents: int | None = None) -> None:
        """The evaluation under way ended, after `documents` documents (default: all of them): with `score` from 0
        to 1 (None: no score), on the whole set or not, and without error or not."""
        with self._lock:
            job = self.job
            if job is None:
                return
            now = int(self._clock())
            done = job["documents_total"] if documents is None else int(documents)
            if ok and done > 0 and now > job["started_at"]:
                self._pace = (now - job["started_at"]) / done
            micro = round(score * 1_000_000) if isinstance(score, (int, float)) and 0 <= score <= 1 else None
            self.last = {"round": self.round, "kind": job["kind"], "miner": job["miner"], "score_micro": micro,
                         "full": bool(full), "ok": bool(ok), "finished_at": now}
            self.job, self.state = None, "idle"
            self.changed.set()

    def refused(self, miner: str, reason: str, original: str | None = None) -> None:
        """A package of `miner` is not evaluated, for `reason` (one of REFUSED); a copy names `original`, the hotkey
        whose package it copies. An evaluation of `miner` under way ends."""
        if reason not in REFUSED:
            raise ValueError(f"unknown reason {reason!r}")
        with self._lock:
            self.last = {"round": self.round, "kind": "exam", "miner": miner, "score_micro": None, "full": False,
                         "ok": False, "finished_at": int(self._clock()), "refused": reason}
            if original is not None:
                self.last["copy_of"] = original
            if self.job is not None and self.job["miner"] == miner:
                self.job, self.state = None, "idle"
            self.changed.set()

    def body(self, hotkey: str, version: str, ts: int) -> dict:
        """The heartbeat for this moment, without its signature; "job" and "last_result" only when there is one."""
        with self._lock:
            body = {"v": 1, "hotkey": hotkey, "ts": int(ts), "round": self.round, "state": self.state,
                    "version": version}
            if self.job is not None:
                body["job"] = dict(self.job)
            if self.last is not None:
                body["last_result"] = dict(self.last)
            return body


def host(url: str) -> str:
    """The host of an address, to name it in logs without a path or query that may hold a token."""
    return urllib.parse.urlsplit(url).hostname or "?"


def post(url: str, data: bytes) -> None:
    """POST one heartbeat; raises unless the service took it."""
    request = urllib.request.Request(url, data=data, method="POST", headers={
        "content-type": "application/json", "user-agent": "pecunia-validator"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:  # 4xx and 5xx raise HTTPError
        if reply.status not in (200, 202, 204):
            raise RuntimeError(f"the service answered {reply.status}")


class Heartbeat:
    """Sends `status` to `url` from a thread of its own: every INTERVAL seconds, and soon after the state changes.
    `sign(body)` returns the body's signature by `hotkey` ("0x" and 128 hex digits). A heartbeat that fails is not
    sent again, since the next one replaces it, and nothing here can stop or slow the validator."""

    def __init__(self, url: str, status: Status, hotkey: str, version: str, sign, clock=time.time, send=post):
        if not url.startswith(("https://", "http://")):
            raise ValueError("--status-url must be an https:// or http:// address")
        self.url, self.status, self.hotkey, self.version, self.sign = url, status, hotkey, version, sign
        self.clock, self.send_data = clock, send
        self.last_ts, self.failing = 0, False
        self._stop, self._thread = threading.Event(), None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="status-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.status.changed.set()
        if self._thread is not None:
            self._thread.join(TIMEOUT + QUIET + 1)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.send()
            self.status.changed.wait(INTERVAL)
            self.status.changed.clear()
            self._stop.wait(QUIET)

    def send(self) -> bool:
        """Send one heartbeat now; returns whether the service took it."""
        ts = max(int(self.clock()), self.last_ts + 1)  # the service takes only a newer one than the last it took
        body = self.status.body(self.hotkey, self.version, ts)
        if not check(body):
            self._failed("this validator's status is not a valid heartbeat (is the hotkey an SS58 address?)")
            return False
        try:
            data = json.dumps({**body, "signature": self.sign(body)}, separators=(",", ":"),
                              ensure_ascii=False).encode("utf-8")
            if len(data) > MAX_BYTES:
                raise ValueError(f"the heartbeat weighs {len(data)} bytes, more than {MAX_BYTES}")
            self.send_data(self.url, data)
        except Exception as exc:  # the service is down, refused it, or the signer is away: the next one may pass
            self._failed(str(exc)[:200])
            return False
        self.last_ts = ts
        if self.failing:
            log.info("status heartbeats are taken again")
            self.failing = False
        return True

    def _failed(self, why: str) -> None:
        if not self.failing:  # said once, not every INTERVAL seconds
            log.warning("a status heartbeat failed: %s; trying again every %d seconds", why, INTERVAL)
            self.failing = True
