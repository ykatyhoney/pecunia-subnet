"""The status heartbeat: what a validator sends, how it is signed, and that it never gets in the validator's way."""
import hashlib
import http.server
import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest

from pecunia import signer, status
from pecunia.chain import BittensorChain, FakeChain

BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"  # a well-known development key


def ss58(seed: int, prefix: int = 42) -> str:
    """A valid SS58 address of a made-up 32-byte key."""
    raw = bytes([prefix]) + hashlib.sha256(str(seed).encode()).digest()
    raw += hashlib.blake2b(b"SS58PRE" + raw, digest_size=64).digest()[:2]
    number, text = int.from_bytes(raw, "big"), ""
    while number:
        number, digit = divmod(number, 58)
        text = BASE58[digit] + text
    return "1" * (len(raw) - len(raw.lstrip(b"\0"))) + text


VALIDATOR, MINER = ss58(1), ss58(2)


class Clock:
    def __init__(self, t: int = 1_800_000_000):
        self.t = t

    def __call__(self) -> int:
        return self.t


def good() -> dict:
    return {"v": 1, "hotkey": VALIDATOR, "ts": 1_800_000_000, "round": 5, "state": "evaluating", "version": "0.2.0",
            "job": {"kind": "exam", "miner": MINER, "documents_done": 1, "documents_total": 2,
                    "started_at": 1_799_999_000, "eta_at": None},
            "last_result": {"round": 4, "kind": "exam", "miner": MINER, "score_micro": 500_000, "full": True,
                            "ok": True, "finished_at": 1_799_990_000}}


def test_addresses_are_checked_down_to_their_checksum():
    assert status.is_ss58(ALICE) and status.is_ss58(VALIDATOR) and status.is_ss58(ss58(3, prefix=0))
    typo = ALICE[:-1] + "Z"
    for text in (typo, "validator", "", None, 5, ALICE + "1", "1" * 48, ALICE[:-1] + "0", ALICE.replace("5", "6", 1)):
        assert not status.is_ss58(text)


def test_a_heartbeat_holds_the_allowed_fields_only_and_is_signed_after_the_prefix():
    clock = Clock()
    now = status.Status(clock)
    now.set(round_index=20797)
    now.begin("exam", MINER, 200)
    clock.t += 100
    now.advance(40)
    body = now.body(VALIDATOR, "0.2.0", clock())
    assert status.check(body) and body["state"] == "evaluating" and body["round"] == 20797
    assert body["job"] == {"kind": "exam", "miner": MINER, "documents_done": 40, "documents_total": 200,
                           "started_at": 1_800_000_000, "eta_at": 1_800_000_500}   # 2.5 s a document so far
    assert status.message(body) == b"pecunia-status-v1:" + json.dumps(body, sort_keys=True,
                                                                       separators=(",", ":")).encode()
    assert status.check({**good(), "job": None, "last_result": None}) and status.check(good())


def test_an_evaluation_ends_with_its_result_and_sets_the_pace_of_the_next():
    clock = Clock()
    now = status.Status(clock)
    now.set(round_index=7)
    now.begin("baseline", None, 100)
    assert now.job["eta_at"] is None   # no pace known yet
    clock.t += 300
    now.end(0.7123456, True, True)
    assert now.state == "idle" and now.job is None
    assert now.last == {"round": 7, "kind": "baseline", "miner": None, "score_micro": None, "full": True,
                        "ok": True, "finished_at": clock.t}   # the base model's score is never shown
    now.begin("exam", MINER, 50)
    assert now.job["eta_at"] == clock.t + 150   # 3 seconds a document, as the last one took
    clock.t += 10
    now.end(None, False, False, 0)
    assert now.last["score_micro"] is None and now.last["ok"] is False and now.last["miner"] == MINER
    for score in (float("nan"), -0.1, 1.5):
        now.begin("exam", MINER, 1)
        now.end(score, True, True)
        assert now.last["score_micro"] is None
    now.begin("exam", MINER, 1)
    now.end(0.7123456, True, True)
    assert now.last["score_micro"] == 712346    # a submission's score, in millionths
    now.begin("exam", MINER, 30)
    assert now.job["eta_at"] == clock.t + 90    # failures and instant ends leave the pace alone


def test_a_package_refused_as_a_copy_ends_its_evaluation_and_names_the_original():
    clock = Clock()
    now = status.Status(clock)
    now.set(round_index=3)
    now.begin("exam", MINER, 20)
    now.refused(MINER, "copy", ALICE)
    assert now.job is None and now.state == "idle"
    assert now.last == {"round": 3, "kind": "exam", "miner": MINER, "score_micro": None, "full": False,
                        "ok": False, "finished_at": clock.t, "refused": "copy", "copy_of": ALICE}
    assert status.check(now.body(VALIDATOR, "0.2.0", clock.t))
    now.begin("exam", MINER, 20)
    now.refused(ss58(3), "copy", ALICE)   # another miner's package: the evaluation under way goes on
    assert now.job is not None and now.last["miner"] == ss58(3)
    with pytest.raises(ValueError):
        now.refused(MINER, "slow")


def test_states_and_the_end_of_an_error():
    now = status.Status(Clock())
    assert now.set("setting_weights") == "idle"
    now.begin("exam", MINER, 10)
    assert now.set("setting_weights") == "evaluating" and now.job is None   # any other state ends the evaluation
    now.set("error")
    now.resume(3)
    assert now.state == "idle" and now.round == 3
    now.set("setting_weights")
    now.resume(4)
    assert now.state == "setting_weights"   # only an error ends with a new pass
    now.begin("confirm", MINER, 5)
    assert now.state == "confirming"
    with pytest.raises(ValueError):
        now.set("downloading")
    with pytest.raises(ValueError):
        now.begin("training", None, 1)


@pytest.mark.parametrize("change", [
    lambda b: b.update(note="hello"),                        # a field that is not allowed
    lambda b: b.pop("version"),                              # a required one missing
    lambda b: b.update(v=True),
    lambda b: b.update(v=2),
    lambda b: b.update(hotkey="validator"),
    lambda b: b.update(ts=1.8e9),                            # every number is an integer
    lambda b: b.update(round=True),
    lambda b: b.update(state="downloading alice/adapter"),   # no free text anywhere
    lambda b: b.update(version="0.2.0 (patched)"),
    lambda b: b.update(job="evaluating"),
    lambda b: b["job"].update(path="/data/a"),
    lambda b: b["job"].update(kind="train"),
    lambda b: b["job"].update(miner="alice/adapter"),
    lambda b: b["job"].update(documents_done=-1),
    lambda b: b["job"].update(documents_total=100_001),
    lambda b: b["job"].update(eta_at="soon"),
    lambda b: b["last_result"].update(score_micro=1_000_001),
    lambda b: b["last_result"].update(score_micro=0.5),
    lambda b: b["last_result"].update(full=1),
    lambda b: b["last_result"].pop("ok"),
    lambda b: b.update(paid_today={MINER: 4}),               # more than a day allows
    lambda b: b.update(paid_today={"alice": 1}),             # not an address
    lambda b: b.update(paid_today=[MINER]),
    lambda b: b.update(settled_round=-1),
    lambda b: b["job"].update(scores_micro=[1]),             # a submission's final score only: no document's
    lambda b: b["last_result"].update(scores_micro=[500_000]),
    lambda b: b["last_result"].update(tiers=[1]),
    lambda b: b["last_result"].update(average_micro=500_000),
    lambda b: b["last_result"].update(base_scores_micro=[100_000]),   # and nothing of the base model's
    lambda b: b["last_result"].update(base_average_micro=100_000),
    lambda b: b["last_result"].update(kind="baseline", miner=None),   # a baseline's result carries no score
    lambda b: b["last_result"].update(kind="confirm"),                # a confirmation's result is never sent,
    lambda b: b["last_result"].update(kind="confirm", score_micro=None),   # with a score or without
    lambda b: b["last_result"].update(refused="over_daily_limit", copy_of=MINER),
    lambda b: b["last_result"].update(refused="slow"),       # a reason that is not one
    lambda b: b["last_result"].update(copy_of=MINER),        # an original named for no copy
    lambda b: b["last_result"].update(refused="copy", copy_of="alice/adapter"),
    lambda b: b["last_result"].update(refused="failed", copy_of=MINER),   # only a copy names an original
    lambda b: b["job"].update(committed_block=120),                   # a pack is named by both its numbers...
    lambda b: b["last_result"].update(event=3),             # ...or by neither
    lambda b: b["job"].update(committed_block=120, event=-1),
    lambda b: b["job"].update(committed_block="120", event=3),
    lambda b: b["last_result"].update(committed_block=120, event=True),
    lambda b: b["last_result"].update(committed_block=120, event=(1 << 20) + 1),
])
def test_check_refuses_anything_else(change):
    body = good()
    change(body)
    assert not status.check(body, 3)   # 3: the contract's submissions_per_day


def test_a_weekly_heartbeat_shows_a_packs_final_score_only_and_the_days_paid_submissions():
    clock, other, idle = Clock(), ss58(3), ss58(4)
    now = status.Status(clock)
    now.resume(2971)
    now.week(2970, {MINER: 4, other: 1, idle: 0}, 3)        # 3: the contract's submissions_per_day
    now.begin("baseline", None, 4)
    now.end(0.25, True, True)
    body = now.body(VALIDATOR, "0.2.0", clock())
    assert status.check(body, 3) and body["last_result"]["score_micro"] is None   # the base model's is never shown
    now.begin("exam", MINER, 4, pack=(120, 3))                # the pack paid for by the 4th event of block 120
    body = now.body(VALIDATOR, "0.2.0", clock())
    assert status.check(body, 3) and set(body["job"]) == status.JOB | set(status.PACK)
    assert (body["job"]["committed_block"], body["job"]["event"]) == (120, 3)
    now.end(0.5, True, True)
    now.begin("confirm", MINER, 4, pack=(120, 3))
    assert now.state == "confirming" and status.check(now.body(VALIDATOR, "0.2.0", clock()), 3)
    now.end(None, True, True, shown=False)                   # a confirmation's result is never shown
    body = now.body(VALIDATOR, "0.2.0", clock())
    assert status.check(body, 3)
    assert body["paid_today"] == {MINER: 3, other: 1} and body["settled_round"] == 2970   # at most 3 are shown
    assert body["last_result"] == {
        "round": 2971, "kind": "exam", "miner": MINER, "score_micro": 500_000, "full": True, "ok": True,
        "finished_at": clock.t, "committed_block": 120, "event": 3}
    now.refused(other, "over_daily_limit", pack=(130, 0))
    body = now.body(VALIDATOR, "0.2.0", clock())
    assert status.check(body, 3) and (body["last_result"]["committed_block"], body["last_result"]["event"]) == (130, 0)
    now.refused(other, "failed", pack=(140, 2))                # a pack that scores nothing for good
    body = now.body(VALIDATOR, "0.2.0", clock())
    assert status.check(body, 3) and body["last_result"]["refused"] == "failed" and "copy_of" not in body["last_result"]
    assert "settled_round" not in status.Status(clock).body(VALIDATOR, "0.2.0", clock())   # only once it is known
    now.week(2970, {MINER: 4}, 5)                             # a contract that allows 5 a day shows 4
    body = now.body(VALIDATOR, "0.2.0", clock())
    assert body["paid_today"] == {MINER: 4} and status.check(body, 5) and not status.check(body, 3)
    assert not status.check(body)                             # no paid submission is shown without the contract's limit


def test_heartbeats_are_signed_and_each_is_newer_than_the_last():
    sent, clock = [], Clock()
    beat = status.Heartbeat("https://status.example/v1/heartbeat", status.Status(clock), VALIDATOR, "0.2.0",
                            lambda body: "0x" + "ab" * 64, clock, lambda url, data: sent.append((url, json.loads(data))))
    assert beat.send() and beat.send()    # twice in the same second
    (url, first), (_, second) = sent
    assert url == "https://status.example/v1/heartbeat" and first["signature"] == "0x" + "ab" * 64
    assert status.check({k: v for k, v in first.items() if k != "signature"})
    assert second["ts"] == first["ts"] + 1


def test_a_failing_service_is_logged_once_and_never_raises(caplog):
    caplog.set_level(logging.INFO, logger="pecunia.status")
    clock, calls = Clock(), []

    def refuse(url, data):
        calls.append(data)
        raise OSError("connection refused")
    beat = status.Heartbeat("http://127.0.0.1:9/hb", status.Status(clock), VALIDATOR, "0.2.0",
                            lambda body: "0x" + "00" * 64, clock, refuse)
    assert not beat.send() and not beat.send()
    assert len(calls) == 2 and caplog.text.count("a status heartbeat failed") == 1
    beat.send_data = lambda url, data: None
    assert beat.send() and "taken again" in caplog.text

    def signer_away(body):
        raise signer.SignerError("the signer cannot be reached")
    beat.sign = signer_away
    assert not beat.send()


def test_a_status_that_is_not_a_heartbeat_is_neither_signed_nor_sent():
    sent = []
    beat = status.Heartbeat("https://status.example/hb", status.Status(Clock()), "validator", "0.2.0",
                            lambda body: pytest.fail("signed"), Clock(), lambda url, data: sent.append(data))
    assert not beat.send() and not sent
    with pytest.raises(ValueError):
        status.Heartbeat("file:///etc/passwd", status.Status(), VALIDATOR, "0.2.0", lambda body: "")


def test_the_heartbeat_thread_posts_json_and_comes_soon_after_a_change(monkeypatch):
    received = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["content-length"]))
            received.append((self.path, self.headers["content-type"], json.loads(data)))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(status, "QUIET", 0)
    now = status.Status()
    beat = status.Heartbeat(f"http://127.0.0.1:{server.server_port}/v1/validator/heartbeat", now, VALIDATOR, "0.2.0",
                            lambda body: "0x" + "cd" * 64)

    def wait_for(found) -> bool:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if found():
                return True
            time.sleep(0.02)
        return False
    beat.start()
    try:
        assert wait_for(lambda: received)
        now.begin("exam", MINER, 10)   # a change: it goes out without waiting the 30 seconds
        assert wait_for(lambda: any(r[2]["state"] == "evaluating" for r in received))
    finally:
        beat.stop()
        server.shutdown()
        server.server_close()
    path, kind, body = received[-1]
    assert path == "/v1/validator/heartbeat" and kind == "application/json" and body["job"]["miner"] == MINER


def test_the_signer_signs_a_heartbeat_of_its_own_hotkey_and_nothing_else(tmp_path):
    chain = FakeChain(tmp_path / "chain.json", hotkey=VALIDATOR)
    body = good()
    assert signer.handle(chain, {"op": "status", "body": body}) == {
        "ok": True, "result": "0x" + hashlib.sha512(status.message(body)).hexdigest()}
    for wrong in ({**body, "hotkey": MINER}, {**body, "note": "x"}, "pecunia-status-v1:{}", None):
        assert signer.handle(chain, {"op": "status", "body": wrong})["ok"] is False


def test_a_validator_with_a_signer_has_its_heartbeats_signed_there(tmp_path):
    chain = FakeChain(tmp_path / "chain.json", hotkey=VALIDATOR)
    chain.save()
    path = tmp_path / "s.sock"
    server = signer.Server(path, chain)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        signed = signer.SignedChain(FakeChain(chain.path, hotkey=VALIDATOR), signer.Client(path))
        body = good()
        assert signed.sign_status(body) == "0x" + hashlib.sha512(status.message(body)).hexdigest()
        with pytest.raises(signer.SignerError, match="only a status heartbeat"):
            signed.sign_status({**body, "hotkey": MINER})
    finally:
        server.shutdown()
        server.server_close()


def test_a_heartbeat_does_not_wait_behind_weights_being_set(tmp_path, monkeypatch):
    monkeypatch.setattr(signer, "STATUS_SECONDS", 0.3)
    setting, release = threading.Event(), threading.Event()

    class Slow(FakeChain):
        def set_weights(self, weights):
            setting.set()
            release.wait(20)   # waiting for its block
            super().set_weights(weights)

    chain = Slow(tmp_path / "chain.json", hotkey=VALIDATOR)
    chain.save()
    path = tmp_path / "s.sock"
    server = signer.Server(path, chain)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = signer.Client(path)
        signed = signer.SignedChain(FakeChain(chain.path, hotkey=VALIDATOR), client)
        weights = threading.Thread(target=client.call, args=("set_weights",), kwargs={"weights": {"1": 1.0}})
        weights.start()
        assert setting.wait(10)
        started = time.monotonic()
        with pytest.raises(signer.SignerError):
            signed.sign_status(good())
        assert time.monotonic() - started < 5
        release.set()
        weights.join(20)
        body = good()
        assert signed.sign_status(body) == "0x" + hashlib.sha512(status.message(body)).hexdigest()
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_a_wallet_signs_the_prefixed_body_with_its_hotkey():
    chain = object.__new__(BittensorChain)  # skips opening a wallet
    signed = []
    chain.hotkey = VALIDATOR
    chain.wallet = SimpleNamespace(hotkey=SimpleNamespace(sign=lambda data: signed.append(data) or b"\x01" * 64))
    body = good()
    assert chain.sign_status(body) == "0x" + "01" * 64 and signed == [status.message(body)]
    with pytest.raises(ValueError):
        chain.sign_status({**body, "hotkey": MINER})
    chain.wallet = None
    with pytest.raises(RuntimeError, match="read-only"):
        chain.sign_status(body)
