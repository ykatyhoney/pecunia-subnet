"""Keeping the validator's hotkey out of the process that reads miners' files.

A validator downloads and parses files strangers send it, and hands them to a large inference engine. A flaw
anywhere in that path would give an attacker what the process can reach; if that includes the hotkey, the
attacker can set the subnet's weights for as long as the key is valid, from anywhere. So the key can live in a
separate, small process, the signer, run as another user. The validator reaches it over a Unix socket and can
ask for five things only:

  {"op": "hotkey"}                                 the hotkey's ss58 address
  {"op": "can_set_weights"}                        whether the chain's rate limit allows weights now
  {"op": "set_weights", "weights": {uid: weight}}  non-negative finite weights, at most MAX_UIDS of them
  {"op": "commit", "data": "<text>"}               only a report hash ("report:<round>:<sha256>") or an exam
                                                   digest ("exam:<round>:<sha256>"); validators honour an exam
                                                   digest only from the owner's hotkey
  {"op": "status", "body": {...}}                  the signature of a status heartbeat of this hotkey: only a
                                                   body that pecunia/status.py's check() accepts, signed after
                                                   its fixed prefix

One JSON object per connection, one JSON reply: {"ok": true, "result": ...} or {"ok": false, "error": "..."}.
A compromised validator can still ask for wrong weights while it is compromised, but it cannot take the key with
it, sign anything but a heartbeat, or commit something that is not a report or an exam.
"""
from __future__ import annotations

import json
import logging
import math
import os
import socket
import socketserver
from pathlib import Path

from . import exam as exams, report as reports, status

log = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 1 << 20
MAX_UIDS = 4096
TIMEOUT = 30          # seconds a client may take to send its request
REPLY_SECONDS = 600   # how long a client waits for a reply: setting weights waits for inclusion in a block
STATUS_SECONDS = 5    # but not for a heartbeat's signature: while weights are set, the next heartbeat tries again


class SignerError(RuntimeError):
    """The signer refused a request, or could not be reached."""


def allowed_commitment(data) -> bool:
    return (isinstance(data, str) and len(data.encode()) <= 128
            and (reports.parse_commitment(data) is not None or exams.parse_commitment(data) is not None))


def checked_weights(weights) -> dict[int, float]:
    """uid -> weight from a request, or SignerError."""
    if not isinstance(weights, dict) or not 0 < len(weights) <= MAX_UIDS:
        raise SignerError(f"weights must map 1 to {MAX_UIDS} uids to weights")
    found = {}
    for uid, weight in weights.items():
        uid = int(uid) if isinstance(uid, str) and uid.isdigit() else uid
        if type(uid) is not int or not 0 <= uid < 65536:
            raise SignerError("a uid is not an integer from 0 to 65535")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise SignerError("a weight is not a finite number of at least 0")
        found[uid] = float(weight)
    if sum(found.values()) <= 0:
        raise SignerError("the weights sum to 0")
    return found


def handle(chain, request) -> dict:
    """The reply to one request, performed on `chain` (which holds the key)."""
    try:
        if not isinstance(request, dict):
            raise SignerError("a request is a JSON object")
        op = request.get("op")
        if op == "hotkey":
            return {"ok": True, "result": chain.hotkey}
        if op == "can_set_weights":
            return {"ok": True, "result": bool(chain.can_set_weights())}
        if op == "set_weights":
            weights = checked_weights(request.get("weights"))
            chain.set_weights(weights)
            log.info("weights set for %d uids", len(weights))
            return {"ok": True, "result": None}
        if op == "commit":
            if not allowed_commitment(request.get("data")):
                raise SignerError("only a report hash or an exam digest may be committed")
            chain.commit(request["data"])
            log.info("committed %s", request["data"])
            return {"ok": True, "result": None}
        if op == "status":  # every 30 seconds: not logged
            body = request.get("body")
            if not status.check(body) or body.get("hotkey") != chain.hotkey:
                raise SignerError("only a status heartbeat of this hotkey may be signed")
            return {"ok": True, "result": chain.sign_status(body)}
        raise SignerError(f"unknown request {str(op)[:40]!r}")
    except SignerError as exc:
        log.warning("refused a request: %s", exc)
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # the chain refused: tell the validator, which tries again later
        log.warning("a request failed: %s", str(exc)[:300])
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.connection.settimeout(TIMEOUT)
        try:
            line = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            if len(line) > MAX_REQUEST_BYTES:
                reply = {"ok": False, "error": "request too long"}
            else:
                reply = handle(self.server.chain, json.loads(line))
        except (ValueError, OSError) as exc:
            reply = {"ok": False, "error": f"unreadable request: {str(exc)[:100]}"}
        try:
            self.wfile.write(json.dumps(reply).encode() + b"\n")
        except OSError:
            pass


class Server(socketserver.UnixStreamServer):
    """The signer: serves requests on a Unix socket, one at a time, so weights and commitments never interleave.
    The socket is made readable and writable by its owner and group only: put the validator's user in that group."""

    def __init__(self, path: Path, chain, mode: int = 0o660):
        path = Path(path)
        if path.exists() or path.is_symlink():
            path.unlink()
        self.chain = chain
        super().__init__(str(path), _Handler)
        os.chmod(path, mode)


class Client:
    """The validator's side: a connection per request."""

    def __init__(self, path: Path):
        self.path = str(path)

    def call(self, op: str, timeout: float = REPLY_SECONDS, **fields):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(timeout)
                connection.connect(self.path)
                connection.sendall(json.dumps({"op": op, **fields}).encode() + b"\n")
                data = b""
                while not data.endswith(b"\n") and len(data) <= MAX_REQUEST_BYTES:
                    chunk = connection.recv(65536)
                    if not chunk:
                        break
                    data += chunk
        except OSError as exc:
            raise SignerError(f"the signer at {self.path} cannot be reached: {exc}") from None
        try:
            reply = json.loads(data)
        except ValueError:
            raise SignerError("the signer's reply is unreadable") from None
        if not isinstance(reply, dict):
            raise SignerError("the signer's reply is not a JSON object")
        if not reply.get("ok"):
            raise SignerError(f"the signer refused: {reply.get('error')}")
        return reply.get("result")


class SignedChain:
    """A chain whose reads go to `chain` (which holds no key) and whose writes go to the signer."""

    def __init__(self, chain, client: Client):
        self.chain, self.client = chain, client
        self.hotkey = chain.hotkey

    def __getattr__(self, name):
        return getattr(self.chain, name)

    def can_set_weights(self) -> bool:
        return bool(self.client.call("can_set_weights"))

    def set_weights(self, weights: dict[int, float]) -> None:
        self.client.call("set_weights", weights={str(uid): w for uid, w in weights.items()})

    def commit(self, data: str) -> None:
        self.client.call("commit", data=data)

    def sign_status(self, body: dict) -> str:
        return self.client.call("status", timeout=STATUS_SECONDS, body=body)
