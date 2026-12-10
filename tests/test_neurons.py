"""End-to-end runs of the miner and validator on a fake chain, a local hub and an answer-echoing engine."""
import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from pecunia import benchmark, contract as contracts, status, weights
from pecunia.adapter import sha256_file
from pecunia.chain import FakeChain, Neuron
from pecunia.commitment import Submission
from pecunia.hub import FetchError, LocalHub
from pecunia.inference import EchoEngine
from tests.helpers import CONTRACT, make_adapter, make_pool

ROOT = Path(__file__).resolve().parents[1]
SMALL = dataclasses.replace(CONTRACT, documents_per_round=10, round_blocks=1000)
# Blanked in this order to make an answer worse: each of the first three costs more than first_mover_margin.
FIELDS = ("grand_total", "invoice_date", "invoice_number", "currency")


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "neurons" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


miner, validator = load("miner"), load("validator")


@pytest.fixture(autouse=True)
def daily_contract(monkeypatch):
    """These tests are of contract-v1.1: here the command line defaults to it."""
    monkeypatch.setattr(contracts, "DEFAULT_PATH", contracts.V1_PATH)


@pytest.fixture
def world(tmp_path):
    chain = FakeChain(tmp_path / "chain.json")
    for uid, hotkey in enumerate(["alice", "bob", "carol", "dave"], 1):
        chain.add_neuron(Neuron(uid, hotkey, 0.0, False, 1))
    return tmp_path, chain.path, LocalHub(tmp_path / "hub"), benchmark.load_pool([make_pool(tmp_path / "pool")])


def at(chain_path, block, **changes) -> FakeChain:
    """The fake chain, reloaded from its file, moved to `block` and with `changes` to its data."""
    chain = FakeChain(chain_path)
    chain.data.update(block=block, **changes)
    chain.save()
    return chain


def submit(chain_path, hub, hotkey, repo, adapter, block):
    at(chain_path, block)
    assert miner.main(["submit", str(adapter), "--repo", repo, "--wallet.hotkey", hotkey,
                       "--fake-chain", str(chain_path), "--local-hub", str(hub.root)]) == 0


def deregister(chain_path, hotkey):
    chain = FakeChain(chain_path)
    chain.data["neurons"] = [n for n in chain.data["neurons"] if n["hotkey"] != hotkey]
    chain.save()


def fill_of(adapter_dir) -> int:
    return (Path(adapter_dir) / "adapter_model.safetensors").read_bytes()[-1]


def engine(pool, wrong=lambda adapter_dir: 0, calls=None):
    """Ground-truth answers with wrong(adapter_dir) fields blanked on every document; the base model finds nothing."""
    answers = {d.id: json.loads(json.dumps(d.gt, default=float)) for d in pool}

    def answer(adapter_dir, request):
        if calls is not None:
            calls.append(adapter_dir)
        if adapter_dir is None:
            return "{}"
        gt = dict(answers[request.document_id])
        for field in FIELDS[:wrong(adapter_dir)]:
            gt[field] = None
        return json.dumps(gt)
    return EchoEngine(answer)


def by_fill(scores: dict):
    """wrong(adapter_dir) from {fill byte: fields blanked}."""
    return lambda adapter_dir: scores[fill_of(adapter_dir)]


def run(tmp_path, chain_path, hub, eng, pool, state, block, contract=SMALL, **changes):
    return validator.step(at(chain_path, block, **changes), hub, eng, contract, 1, pool, state, tmp_path / "work")


def key_of(chain_path, hotkey) -> str:
    s = Submission.parse(FakeChain(chain_path).data["commitments"][hotkey]["data"])
    return f"{hotkey}|{s.repo}|{s.revision}|{s.sha}"


def outcome(state, chain_path, hotkey) -> dict:
    """What the validator made of a hotkey's current commitment: its package's result, or why it scores nothing."""
    key = key_of(chain_path, hotkey)
    if key in state.failures:
        return {"score": None, "error": state.failures[key]}
    return state.results[state.resolved[key]["package"]]


class Flaky(LocalHub):
    """A hub that answers like an outage for the repos in `down`, like a private repo for those in `hidden`, and
    fails only downloads for those in `slow`."""
    down: set = set()
    hidden: set = set()
    slow: set = set()
    full: set = set()

    def _check(self, submission):
        if submission.repo in self.down:
            raise FetchError("model info: Hugging Face answered HTTP 503", transient=True)
        if submission.repo in self.hidden:
            raise FetchError("model info: not publicly readable (HTTP 401)", unreadable=True)

    def resolve(self, submission, hotkey, max_bytes):
        self._check(submission)
        return super().resolve(submission, hotkey, max_bytes)

    def download(self, submission, package, dest):
        self._check(submission)
        if submission.repo in self.slow:
            raise FetchError("download of adapter_model.safetensors: ReadTimeout: timed out", transient=True)
        if submission.repo in self.full:
            raise FetchError("local error: [Errno 28] No space left on device", local=True)
        return super().download(submission, package, dest)


def test_miners_submit_and_the_validator_ranks_them(world):
    tmp_path, chain_path, hub, pool = world
    good, weaker = make_adapter(tmp_path / "good", fill=1), make_adapter(tmp_path / "weaker", fill=2)
    submit(chain_path, hub, "alice", "alice/adapter", good, 100)
    submit(chain_path, hub, "bob", "bob/adapter", weaker, 110)
    submit(chain_path, hub, "carol", "carol/copy", good, 120)  # the same package, committed later
    calls, state = [], validator.State(tmp_path / "state.json")
    eng = engine(pool, by_fill({1: 0, 2: 1}), calls)
    assert run(tmp_path, chain_path, hub, eng, pool, state, 200) == {1: 1.0}  # bob never beat alice; carol copied
    assert FakeChain(chain_path).data["weights"] == {"1": 1.0}
    resolved = {key.partition("|")[0]: info for key, info in state.resolved.items()}
    assert resolved["carol"]["package"] == resolved["alice"]["package"]
    assert outcome(state, chain_path, "bob")["score"] < outcome(state, chain_path, "alice")["score"]
    assert len(calls) == 3 * len(pool) and state.evaluations("carol") == 0  # a copy costs no evaluation
    run(tmp_path, chain_path, hub, eng, pool, state, 210)
    assert len(calls) == 3 * len(pool)  # nothing is evaluated twice in a round
    assert not list((tmp_path / "work").iterdir())  # downloads are deleted after scoring


def test_validator_cli_single_pass(world):
    tmp_path, chain_path, hub, pool = world
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a"), 10)
    at(chain_path, 100)
    manifest = tmp_path / "pool" / "manifests" / "test.jsonl"
    args = ["--benchmark", str(manifest), "--fake-chain", str(chain_path), "--local-hub", str(hub.root),
            "--echo-engine", "--once", "--state-dir", str(tmp_path / "state")]
    assert validator.main(["--netuid", "1", *args]) == 0
    assert FakeChain(chain_path).data["weights"] == {"1": 1.0}
    with pytest.raises(SystemExit):  # the state belongs to subnet 1
        validator.main(["--netuid", "2", *args])


def test_an_adapter_that_breaks_the_contract_scores_nothing(world):
    tmp_path, chain_path, hub, pool = world
    bad = make_adapter(tmp_path / "bad", modules=["model.visual.blocks.0.attn.qkv"])
    chain = at(chain_path, 10)
    chain.hotkey = "dave"
    revision = hub.upload(bad, "dave/bad")
    chain.commit(Submission.of("dave/bad", revision, sha256_file(bad / "adapter_model.safetensors"), "dave").encode())
    state = validator.State(tmp_path / "state.json")
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 500) == {}  # nothing beats the base: no weights
    result = outcome(state, chain_path, "dave")
    assert result["score"] is None and "may not be adapted" in result["error"]
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 510, owner_uid=4) == {}  # none on the owner's uid
    assert FakeChain(chain_path).data["weights"] == {}


def test_a_replayed_commitment_earns_nothing(world):
    tmp_path, chain_path, hub, pool = world
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    chain = at(chain_path, 200)
    chain.data["commitments"]["bob"] = {"data": chain.data["commitments"]["alice"]["data"], "block": 90}  # sent first
    chain.save()
    state = validator.State(tmp_path / "state.json")
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 200) == {1: 1.0}
    bob = outcome(state, chain_path, "bob")
    assert bob["score"] is None and "does not match the committed hash" in bob["error"]


def test_recommitting_keeps_the_first_block(world):
    tmp_path, chain_path, hub, pool = world
    adapter, state = make_adapter(tmp_path / "a", fill=1), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/adapter", adapter, 100)
    run(tmp_path, chain_path, hub, engine(pool), pool, state, 150)        # sees alice's at block 100
    submit(chain_path, hub, "carol", "carol/copy", adapter, 150)          # carol copies it at 150
    submit(chain_path, hub, "alice", "alice/adapter2", adapter, 300)      # alice re-commits it at 300
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 400) == {1: 1.0}


def test_one_bad_submission_cannot_stop_the_pass(world, caplog):
    tmp_path, chain_path, hub, pool = world
    caplog.set_level("INFO", logger="pecunia.validator")

    class Exploding(LocalHub):
        def resolve(self, submission, hotkey, max_bytes):
            if submission.repo == "dave/boom":
                raise ValueError("something nobody expected")
            return super().resolve(submission, hotkey, max_bytes)

    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a"), 100)
    chain = at(chain_path, 105)
    chain.data["commitments"]["dave"] = {"data": f"dave/boom@{'1' * 40}:{'2' * 32}", "block": 105}
    chain.data["commitments"]["carol"] = {"data": f"m/a--b@{'1' * 40}:{'2' * 32}", "block": 106}  # invalid repo id
    chain.data["commitments"]["bob"] = {"data": f"{'a' * 40}/{'b' * 40}@{'1' * 40}:{'2' * 32}", "block": 107}  # too long
    chain.save()
    state = validator.State(tmp_path / "state.json")
    assert run(tmp_path, chain_path, Exploding(hub.root), engine(pool), pool, state, 200) == {1: 1.0}
    dave = outcome(state, chain_path, "dave")
    assert dave["score"] is None and "unexpected error" in dave["error"]
    assert "ignoring the commitment of carol" in caplog.text
    assert not any(k.startswith(("carol", "bob")) for k in [*state.resolved, *state.failures])  # never fetched


def test_submit_checks_the_commitment_before_uploading(world):
    tmp_path, chain_path, hub, pool = world
    with pytest.raises(SystemExit):
        miner.main(["submit", str(make_adapter(tmp_path / "a")), "--repo", f"{'a' * 40}/{'b' * 60}",
                    "--wallet.hotkey", "alice", "--fake-chain", str(chain_path), "--local-hub", str(hub.root)])
    assert not hub.root.exists() and FakeChain(chain_path).data["commitments"] == {}


def test_uploads_never_reuse_a_repo(world):
    tmp_path, chain_path, hub, pool = world
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    with pytest.raises(SystemExit, match="already exists"):
        miner.main(["upload", str(make_adapter(tmp_path / "b", fill=2)), "--repo", "alice/adapter",
                    "--local-hub", str(hub.root)])


def test_weights_are_set_while_the_pass_is_still_running(world):
    tmp_path, chain_path, hub, pool = world
    seen = []

    def wrong(adapter_dir):
        if fill_of(adapter_dir) == 2:  # bob's adapter, evaluated after alice's
            seen.append(FakeChain(chain_path).data["weights"])
            return 1
        return 0

    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/adapter", make_adapter(tmp_path / "b", fill=2), 110)
    run(tmp_path, chain_path, hub, engine(pool, wrong), pool, validator.State(tmp_path / "state.json"), 200)
    assert seen[0] == {"1": 1.0}  # alice was paid before bob's evaluation began


def test_a_refused_weight_update_does_not_stop_the_pass(world):
    tmp_path, chain_path, hub, pool = world

    class Refusing(FakeChain):
        def set_weights(self, weights):
            raise RuntimeError("the hotkey's stake is below the threshold")

    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/adapter", make_adapter(tmp_path / "b", fill=2), 110)
    chain = Refusing(at(chain_path, 200).path)
    state = validator.State(tmp_path / "state.json")
    assert validator.step(chain, hub, engine(pool), SMALL, 1, pool, state, tmp_path / "work") == {1: 1.0}
    assert state.evaluations("bob") == 1 and state.weights == {}


def test_a_uid_that_changes_hands_during_a_pass_is_not_paid_to_the_newcomer(world):
    tmp_path, chain_path, hub, pool = world
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/adapter", make_adapter(tmp_path / "b", fill=2), 110)
    chain = at(chain_path, 200)

    def wrong(adapter_dir):
        if fill_of(adapter_dir) == 2:  # while bob's adapter runs, alice deregisters and erin takes uid 1
            chain.data["neurons"] = [n for n in chain.data["neurons"] if n["uid"] != 1]
            chain.data["neurons"].append(dataclasses.asdict(Neuron(1, "erin", 0.0, False, 199)))
            return 1
        return 0

    state = validator.State(tmp_path / "state.json")
    assert 1 not in validator.step(chain, hub, engine(pool, wrong), SMALL, 1, pool, state, tmp_path / "work")


def test_copies_earn_nothing_after_the_original_moves_on(world):
    tmp_path, chain_path, hub, pool = world
    first, better = make_adapter(tmp_path / "x", fill=2), make_adapter(tmp_path / "y", fill=1)
    eng, state = engine(pool, by_fill({1: 0, 2: 1})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/x", first, 100)
    submit(chain_path, hub, "carol", "carol/x", first, 150)  # carol copies alice's adapter
    assert run(tmp_path, chain_path, hub, eng, pool, state, 200) == {1: 1.0}
    submit(chain_path, hub, "alice", "alice/y", better, 300)  # alice moves on; carol still holds the copy
    assert run(tmp_path, chain_path, hub, eng, pool, state, 400) == {1: 1.0}
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == {1: 1.0}  # a new round: x is remembered as alice's


def test_a_replaced_record_stays_in_the_ranking_while_it_matters(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 1, 2: 1, 3: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)  # x nudged: scores the same
    assert run(tmp_path, chain_path, hub, eng, pool, state, 250) == {1: 1.0}
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=3), 300)
    assert run(tmp_path, chain_path, hub, eng, pool, state, 400) == {1: 1.0}
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == {1: 1.0}  # x is still scored in later rounds
    assert len(state.ghosts) == 1
    submit(chain_path, hub, "bob", "bob/c", make_adapter(tmp_path / "c", fill=4), 1200)  # bob moves on too
    eng = engine(pool, by_fill({1: 1, 2: 1, 3: 0, 4: 2}))
    run(tmp_path, chain_path, hub, eng, pool, state, 1300)
    assert state.ghosts == {}  # nothing committed during x's time remains


def test_a_replaced_record_keeps_earning_for_its_hotkey(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({3: 3, 1: 1, 2: 1, 4: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "carol", "carol/c", make_adapter(tmp_path / "c", fill=3), 50)
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)  # x nudged
    run(tmp_path, chain_path, hub, eng, pool, state, 250)
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=4), 300)
    new = run(tmp_path, chain_path, hub, eng, pool, state, 1100)
    scores = {hotkey: outcome(state, chain_path, hotkey)["score"] for hotkey in ("carol", "alice")}
    alone = weights.weights([weights.Entry(3, "carol", 50, scores["carol"]), weights.Entry(1, "alice", 300, scores["alice"])],
                            state.results[validator.BASE]["score"], SMALL.first_mover_margin)
    assert new == pytest.approx(alone)  # x's share goes to alice, as if she had committed y straight away


def ghosted_leader(world):
    """Alice's record x (block 100) with carol's nudged copy (150), then alice's better y (300): x is a ghost."""
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 1, 3: 1, 4: 0, 5: 2})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "carol", "carol/x", make_adapter(tmp_path / "c", fill=3), 150)
    assert run(tmp_path, chain_path, hub, eng, pool, state, 200) == {1: 1.0}
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=4), 300)
    assert run(tmp_path, chain_path, hub, eng, pool, state, 400) == {1: 1.0} and len(state.ghosts) == 1
    return eng, state


def test_a_copier_hiding_the_copy_cannot_drop_the_ghost(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = ghosted_leader(world)
    hiding = Flaky(hub.root)
    hiding.hidden = {"carol/x"}  # carol makes the copy's repo private for a round
    assert run(tmp_path, chain_path, hiding, eng, pool, state, 1100) == {1: 1.0}
    assert "not publicly readable" in outcome(state, chain_path, "carol")["error"] and len(state.ghosts) == 1
    hiding.hidden = set()
    assert run(tmp_path, chain_path, hiding, eng, pool, state, 2100) == {1: 1.0}  # public again: still not paid


def test_a_dropped_copy_committed_again_ranks_at_its_new_block(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = ghosted_leader(world)
    submit(chain_path, hub, "carol", "carol/other", make_adapter(tmp_path / "o", fill=5), 500)  # carol drops the copy
    run(tmp_path, chain_path, hub, eng, pool, state, 600)
    assert state.ghosts == {}  # no rival from x's time is left
    submit(chain_path, hub, "carol", "carol/x2", tmp_path / "c", 700)  # and commits the copy again
    assert run(tmp_path, chain_path, hub, eng, pool, state, 800) == {1: 1.0}
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == {1: 1.0}  # ranked at 700, below alice's y


def test_a_rival_moving_repos_keeps_the_ghost(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = ghosted_leader(world)
    submit(chain_path, hub, "carol", "carol/x-moved", tmp_path / "c", 500)  # the same package from a new repo
    run(tmp_path, chain_path, hub, eng, pool, state, 510)  # within the grace period: not read yet
    assert len(state.ghosts) == 1
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == {1: 1.0} and len(state.ghosts) == 1


def test_a_rivals_ghost_keeps_a_ghost(world):
    tmp_path, chain_path, hub, pool = world
    eng = engine(pool, by_fill({1: 2, 2: 1, 3: 0, 4: 3, 5: 3}))
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/y", make_adapter(tmp_path / "y", fill=2), 150)  # beats x
    run(tmp_path, chain_path, hub, eng, pool, state, 200)
    submit(chain_path, hub, "alice", "alice/z", make_adapter(tmp_path / "z", fill=3), 300)  # beats y
    run(tmp_path, chain_path, hub, eng, pool, state, 400)
    submit(chain_path, hub, "bob", "bob/w", make_adapter(tmp_path / "w", fill=4), 500)  # bob moves on, worse
    before = run(tmp_path, chain_path, hub, eng, pool, state, 600)
    assert len(state.ghosts) == 2  # y is kept by alice's z, and x by bob's ghost y
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == pytest.approx(before)


def test_a_ghost_survives_a_round_it_cannot_be_scored_in(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = ghosted_leader(world)
    hiding = Flaky(hub.root)
    hiding.hidden = {"alice/x"}
    run(tmp_path, chain_path, hiding, eng, pool, state, 1100)
    run(tmp_path, chain_path, hiding, eng, pool, state, 1200)  # a later pass in the same round
    assert len(state.ghosts) == 1  # absent this round, not forgotten
    hiding.hidden = set()
    assert run(tmp_path, chain_path, hiding, eng, pool, state, 2100) == {1: 1.0} and len(state.ghosts) == 1


def test_an_outage_fails_no_one(world):
    tmp_path, chain_path, hub, pool = world
    flaky, state = Flaky(hub.root), validator.State(tmp_path / "state.json")
    eng = engine(pool, by_fill({1: 1, 2: 0}))
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)
    final = run(tmp_path, chain_path, flaky, eng, pool, state, 250)
    flaky.down = {"alice/a", "bob/b"}  # Hugging Face is down for the whole next round
    for block in (1100, 1100 + SMALL.max_retry_blocks, 1990):
        assert run(tmp_path, chain_path, flaky, eng, pool, state, block) == final  # the last weights stay
    assert state.failures == {}
    flaky.down = set()
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 2100) == final


def test_a_departed_record_still_raises_the_bar(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 1, 3: 1})), validator.State(tmp_path / "state.json")
    at(chain_path, 0, owner_uid=4)
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "carol", "carol/x", make_adapter(tmp_path / "c", fill=3), 150)  # a nudged copy
    assert run(tmp_path, chain_path, hub, eng, pool, state, 200) == {1: 1.0}
    deregister(chain_path, "alice")
    assert run(tmp_path, chain_path, hub, eng, pool, state, 300) == {}  # x stays, unpaid: carol never beat it
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == {}


def test_a_capped_commitment_still_owns_its_weights(world):
    tmp_path, chain_path, hub, pool = world
    contract, state = dataclasses.replace(SMALL, max_evaluations_per_hotkey=2), validator.State(tmp_path / "s.json")
    for n, block in enumerate((100, 200, 300), 1):
        submit(chain_path, hub, "alice", f"alice/a{n}", make_adapter(tmp_path / f"a{n}", fill=n), block)
        if n < 3:
            run(tmp_path, chain_path, hub, engine(pool), pool, state, block + 50, contract)
    submit(chain_path, hub, "carol", "carol/copy", tmp_path / "a3", 320)  # carol copies alice's capped third
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 350, contract) == {1: 1.0}
    assert state.origin[sha256_file(tmp_path / "a3" / "adapter_model.safetensors")] == [300, "alice"]
    assert state.evaluations("alice") == 2 and state.evaluations("carol") == 1


def test_a_retuned_config_is_a_new_submission(world):
    tmp_path, chain_path, hub, pool = world

    def wrong(adapter_dir):
        if fill_of(adapter_dir) == 5:
            return 1  # bob's adapter
        alpha = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())["lora_alpha"]
        return 0 if alpha == 20 else 2

    eng, state = engine(pool, wrong), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=5), 200)
    run(tmp_path, chain_path, hub, eng, pool, state, 250)
    retuned = make_adapter(tmp_path / "a2", fill=1, lora_alpha=20)  # the same weights, a new lora_alpha
    submit(chain_path, hub, "alice", "alice/a2", retuned, 300)
    new = run(tmp_path, chain_path, hub, eng, pool, state, 400)
    assert set(new) == {1, 2}  # bob's record stands: alice's retune does not inherit block 100


def test_a_pending_retry_holds_back_later_submissions(world):
    tmp_path, chain_path, hub, pool = world
    flaky = Flaky(hub.root)
    flaky.down = {"alice/adapter"}
    eng, state = engine(pool, by_fill({1: 0, 2: 1})), validator.State(tmp_path / "state.json")
    at(chain_path, 0, owner_uid=4)  # so weight on the owner's uid would show
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/adapter", make_adapter(tmp_path / "b", fill=2), 110)
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 200) == {}  # bob may not be a record: wait
    assert FakeChain(chain_path).data["weights"] == {}
    flaky.down = set()
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 210) == {1: 1.0}


def test_records_before_a_pending_retry_are_still_paid(world):
    tmp_path, chain_path, hub, pool = world
    flaky = Flaky(hub.root)
    flaky.down = {"alice/adapter"}
    eng = engine(pool, by_fill({1: 0, 2: 1, 3: 2}))  # alice's is the best, then bob's, then carol's
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "carol", "carol/adapter", make_adapter(tmp_path / "c", fill=3), 50)
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/adapter", make_adapter(tmp_path / "b", fill=2), 110)
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 200) == {3: 1.0}  # carol came first: hers stands
    flaky.down = set()
    assert set(run(tmp_path, chain_path, flaky, eng, pool, state, 210)) == {1, 3}


def test_retries_end_after_max_retry_blocks(world):
    tmp_path, chain_path, hub, pool = world
    flaky = Flaky(hub.root)
    flaky.down = {"alice/adapter"}
    eng, state = engine(pool, by_fill({1: 0, 2: 1, 3: 2})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/adapter", make_adapter(tmp_path / "b", fill=2), 110)
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 200) == {}  # bob's read worked in the same pass
    submit(chain_path, hub, "carol", "carol/adapter", make_adapter(tmp_path / "c", fill=3), 750)
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 800) == {}  # 600 blocks, but reads worked only now
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 810) == {2: 1.0}
    assert "kept failing" in outcome(state, chain_path, "alice")["error"]


def test_a_pass_in_which_every_read_fails_is_an_outage(world):
    tmp_path, chain_path, hub, pool = world
    flaky = Flaky(hub.root)
    flaky.down = {"alice/adapter"}
    eng, state = engine(pool, by_fill({1: 0, 2: 1, 3: 2})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/adapter", make_adapter(tmp_path / "b", fill=2), 110)
    run(tmp_path, chain_path, flaky, eng, pool, state, 200)
    flaky.down = {"alice/adapter", "bob/adapter"}            # now nothing can be read, bob's commitment included
    run(tmp_path, chain_path, flaky, eng, pool, state, 700)  # only alice's read was tried, and it failed
    flaky.down = {"alice/adapter"}
    submit(chain_path, hub, "carol", "carol/adapter", make_adapter(tmp_path / "c", fill=3), 750)
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 810) == {}  # her clock started again at 700
    assert state.failures == {}


def test_a_read_that_fails_alone_is_not_an_outage(world):
    tmp_path, chain_path, hub, pool = world
    flaky = Flaky(hub.root)
    flaky.down = {"alice/adapter"}
    eng, state = engine(pool, by_fill({1: 0, 2: 1})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/adapter", make_adapter(tmp_path / "b", fill=2), 110)
    for block in (200, 300, 500, 700):                       # from 300 on alice's read is the only one tried
        assert run(tmp_path, chain_path, flaky, eng, pool, state, block) == {}   # she may rank first: bob waits
    assert state.failures == {}
    # Reading bob's commitment again worked each time, so this was no outage: after max_retry_blocks she is out
    # of the round, and the ranking is no longer held back by a commitment that cannot be read.
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 200 + SMALL.max_retry_blocks + 10) == {2: 1.0}
    assert "kept failing" in outcome(state, chain_path, "alice")["error"]


def test_a_download_that_fails_alone_does_not_freeze_the_weights(world):
    tmp_path, chain_path, hub, pool = world
    flaky, state = Flaky(hub.root), validator.State(tmp_path / "state.json")
    eng = engine(pool, by_fill({1: 2, 2: 0, 4: 0}))
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 150) == {1: 1.0}
    flaky.slow = {"dave/d"}                                  # dave's package can be read but never downloaded
    submit(chain_path, hub, "dave", "dave/d", make_adapter(tmp_path / "d", fill=4), 160)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)   # better than alice's
    seen = [run(tmp_path, chain_path, flaky, eng, pool, state, block) for block in range(230, 950, 25)]
    assert seen[0] == {1: 1.0}                               # dave ranks before bob: while he may come, bob waits
    assert "kept failing" in outcome(state, chain_path, "dave")["error"]
    assert set(seen[-1]) == {1, 2}                           # but not for good: bob is paid after max_retry_blocks
    # the next round tries dave again, and waits for him no longer than that
    later = [run(tmp_path, chain_path, flaky, eng, pool, state, block) for block in range(1010, 1700, 25)]
    assert set(later[0]) == {1, 2} and set(later[-1]) == {1, 2} and key_of(chain_path, "dave") in state.failures


def test_a_recommitted_package_waits_at_its_first_block(world):
    tmp_path, chain_path, hub, pool = world
    flaky = Flaky(hub.root)
    eng, state = engine(pool, by_fill({1: 0, 2: 1})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/p", make_adapter(tmp_path / "p", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)  # never beats alice's
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 250) == {1: 1.0}
    submit(chain_path, hub, "alice", "alice/p2", tmp_path / "p", 300)  # the same package, from a new repo
    flaky.down = {"alice/p2"}
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 330) == {1: 1.0}  # it may rank at 100: bob waits
    assert FakeChain(chain_path).data["weights"] == {"1": 1.0}
    flaky.down = set()
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 340) == {1: 1.0}


def test_the_last_complete_weights_stay_until_a_new_round_is_ranked(world):
    tmp_path, chain_path, hub, pool = world
    seen = []

    def wrong(adapter_dir):
        if fill_of(adapter_dir) == 2:
            seen.append(FakeChain(chain_path).data["weights"])
            return 0
        return 1

    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)  # better than alice's
    final = run(tmp_path, chain_path, hub, engine(pool, wrong), pool, state, 250)
    assert set(final) == {1, 2}
    run(tmp_path, chain_path, hub, engine(pool, wrong), pool, state, 1100)  # round 1: alice first, then bob
    assert seen[-1] == {str(uid): w for uid, w in final.items()}  # not alice alone while bob waited


def test_the_round_restarts_when_its_documents_change(world):
    tmp_path, chain_path, hub, pool = world
    calls, state = [], validator.State(tmp_path / "state.json")
    run(tmp_path, chain_path, hub, engine(pool, calls=calls), pool, state, 100)
    first = state.fingerprint
    run(tmp_path, chain_path, hub, engine(pool[:1], calls=calls), pool[:1], state, 110)  # a new pool, mid-round
    assert state.fingerprint != first and calls.count(None) == len(pool) + 1  # the base model ran again
    Image.new("RGB", (1654, 2339), "gray").save(pool[0].pages[0])  # a page image replaced on disk
    run(tmp_path, chain_path, hub, engine(pool[:1], calls=calls), pool[:1], state, 120)
    assert calls.count(None) == len(pool) + 2


def test_evaluations_per_hotkey_are_capped(world):
    tmp_path, chain_path, hub, pool = world
    contract, state = dataclasses.replace(SMALL, max_evaluations_per_hotkey=2), validator.State(tmp_path / "s.json")
    eng = engine(pool, lambda a: 0 if fill_of(a) == 9 else 1)  # bob's adapter (fill 9) is the best
    for n, block in enumerate((100, 200, 300), 1):
        submit(chain_path, hub, "alice", f"alice/a{n}", make_adapter(tmp_path / f"a{n}", fill=n), block)
        run(tmp_path, chain_path, hub, eng, pool, state, block + 50, contract)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=9), 360)
    # Alice's third waits for the next round, and bob, who committed after it, is not held back by it.
    assert run(tmp_path, chain_path, hub, eng, pool, state, 400, contract) == {2: 1.0}
    assert state.evaluations("alice") == 2


def test_the_state_belongs_to_one_chain(tmp_path):
    validator.State(tmp_path / "state.json", "finney/7").save()
    assert validator.State(tmp_path / "state.json", "finney/7").chain == "finney/7"
    with pytest.raises(validator.StateMismatch):
        validator.State(tmp_path / "state.json", "test/7")


def test_commit_makes_the_repo_public(world, monkeypatch):
    tmp_path, chain_path, hub, pool = world
    published = []
    monkeypatch.setattr(LocalHub, "publish", lambda self, repo: published.append(repo))
    adapter = make_adapter(tmp_path / "a")
    at(chain_path, 100)
    revision = hub.upload(adapter, "alice/adapter")
    assert miner.main(["commit", str(adapter), "--repo", "alice/adapter", "--revision", revision,
                       "--wallet.hotkey", "alice", "--fake-chain", str(chain_path), "--local-hub", str(hub.root)]) == 0
    assert published == ["alice/adapter"] and "alice" in FakeChain(chain_path).data["commitments"]


def test_a_revision_that_holds_other_weights_is_neither_committed_nor_made_public(world, monkeypatch, capsys):
    tmp_path, chain_path, hub, pool = world
    published = []
    monkeypatch.setattr(LocalHub, "publish", lambda self, repo: published.append(repo))
    uploaded, edited = make_adapter(tmp_path / "a", fill=1), make_adapter(tmp_path / "b", fill=7)
    at(chain_path, 100)
    revision = hub.upload(uploaded, "alice/adapter")
    common = ["--repo", "alice/adapter", "--wallet.hotkey", "alice", "--fake-chain", str(chain_path),
              "--local-hub", str(hub.root)]
    # The commitment would name the folder's weights, the repo holds others: once public, whoever commits their
    # real hash first owns them. The same goes for a revision that is not there at all (a typo).
    for folder, named in ((edited, revision), (uploaded, "0" * 40)):
        with pytest.raises(SystemExit) as stopped:
            miner.main(["commit", str(folder), "--revision", named, *common])
        assert "nothing was committed or made public" in str(stopped.value)
    assert published == [] and "alice" not in FakeChain(chain_path).data["commitments"]


def test_publish_needs_a_commitment_that_names_the_repo_and_its_weights(world, monkeypatch):
    tmp_path, chain_path, hub, pool = world
    published = []
    monkeypatch.setattr(LocalHub, "publish", lambda self, repo: published.append(repo))
    adapter = make_adapter(tmp_path / "a", fill=1)
    at(chain_path, 100)
    revision = hub.upload(adapter, "alice/adapter")
    publish = ["publish", "--repo", "alice/adapter", "--wallet.hotkey", "alice", "--fake-chain", str(chain_path),
               "--local-hub", str(hub.root)]
    with pytest.raises(SystemExit, match="does not name it"):          # nothing committed yet
        miner.main(publish)
    chain = at(chain_path, 110)
    chain.hotkey = "alice"
    chain.commit(Submission.of("alice/adapter", revision, "ab" * 32, "alice").encode())   # other weights' hash
    with pytest.raises(SystemExit, match="does not name the weights"):
        miner.main(publish)
    assert published == []
    chain.commit(Submission.of("alice/adapter", revision, sha256_file(adapter / "adapter_model.safetensors"),
                               "alice").encode())
    assert miner.main(publish) == 0 and published == ["alice/adapter"]


def test_stand_ins_need_a_dry_run(world):
    tmp_path, chain_path, hub, pool = world
    manifest = tmp_path / "pool" / "manifests" / "test.jsonl"
    with pytest.raises(SystemExit):
        validator.main(["--netuid", "1", "--benchmark", str(manifest), "--echo-engine", "--once",
                        "--state-dir", str(tmp_path / "state")])


def test_submissions_that_score_nothing_are_logged(world, caplog):
    tmp_path, chain_path, hub, pool = world
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "a", fill=1), 100)
    hiding = Flaky(hub.root)
    hiding.hidden = {"alice/adapter"}
    submit(chain_path, hub, "carol", "carol/c", make_adapter(tmp_path / "c", fill=3), 120)
    chain = at(chain_path, 150)
    chain.data["commitments"]["bob"] = {"data": chain.data["commitments"]["carol"]["data"], "block": 150}  # a replay
    chain.save()
    with caplog.at_level("WARNING", logger="pecunia.validator"):
        run(tmp_path, chain_path, hiding, engine(pool), pool, validator.State(tmp_path / "state.json"), 200)
    assert "not publicly readable (HTTP 401); not readable yet" in caplog.text
    assert "scores nothing this round: adapter_model.safetensors at that revision does not match" in caplog.text


def test_a_record_stands_while_its_replacement_is_not_public_yet(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 1, 3: 1, 4: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "carol", "carol/x", make_adapter(tmp_path / "c", fill=3), 150)  # a nudged copy
    assert run(tmp_path, chain_path, hub, eng, pool, state, 200) == {1: 1.0}
    hiding = Flaky(hub.root)
    hiding.hidden = {"alice/y"}  # alice commits y but forgets to make the repo public
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=4), 300)
    assert run(tmp_path, chain_path, hiding, eng, pool, state, 400) == {1: 1.0}  # alice is judged by x meanwhile
    hiding.hidden = set()
    assert run(tmp_path, chain_path, hiding, eng, pool, state, 500) == {1: 1.0} and len(state.ghosts) == 1


def test_a_ghost_committed_again_is_current_again(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = ghosted_leader(world)
    submit(chain_path, hub, "alice", "alice/x-again", tmp_path / "x", 500)  # alice goes back to x
    assert run(tmp_path, chain_path, hub, eng, pool, state, 600) == {1: 1.0}
    assert state.ghosts == {} and state.first_block("alice", key_of(chain_path, "alice")) == 100


def test_moving_repos_keeps_a_leaders_weight(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 0, 2: 1})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/p", make_adapter(tmp_path / "p", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)
    assert run(tmp_path, chain_path, hub, eng, pool, state, 250) == {1: 1.0}
    submit(chain_path, hub, "alice", "alice/p-moved", tmp_path / "p", 300)  # the same package, from a new repo
    assert run(tmp_path, chain_path, hub, eng, pool, state, 310) == {1: 1.0}  # not read yet: alice is not dropped
    assert run(tmp_path, chain_path, hub, eng, pool, state, 340) == {1: 1.0}


def test_recommitting_within_the_grace_period_cannot_freeze_the_weights(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 1, 2: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    assert run(tmp_path, chain_path, hub, eng, pool, state, 150) == {1: 1.0}
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 160)  # better than alice's
    revision = hub.upload(tmp_path / "a", "alice/a-again")
    alice = FakeChain(chain_path)
    for n, block in enumerate(range(200, 400, 20)):  # alice re-commits 15 blocks before every pass
        alice = at(chain_path, block - 15)
        alice.hotkey = "alice"
        alice.commit(Submission("alice/a-again", revision, Submission.parse(alice.data["commitments"]["alice"]["data"]).sha).encode()
                     if n % 2 else alice.data["commitments"]["alice"]["data"])
        new = run(tmp_path, chain_path, hub, eng, pool, state, block)
    assert set(new) == {1, 2}  # bob is paid: alice is judged by what she holds until her commitment is read


def test_a_record_moved_to_a_new_repo_is_still_kept_as_a_ghost(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 1, 3: 1, 4: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "carol", "carol/x", make_adapter(tmp_path / "c", fill=3), 150)  # a nudged copy
    run(tmp_path, chain_path, hub, eng, pool, state, 200)
    submit(chain_path, hub, "alice", "alice/x-moved", tmp_path / "x", 220)  # the same package, a new repo
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=4), 230)  # then moves on
    assert run(tmp_path, chain_path, hub, eng, pool, state, 300) == {1: 1.0} and len(state.ghosts) == 1
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == {1: 1.0}


def test_a_record_replaced_before_any_complete_ranking_is_still_kept_as_a_ghost(world):
    tmp_path, chain_path, hub, pool = world
    flaky = Flaky(hub.root)
    flaky.down = {"dave/d"}  # dave's commitment keeps every ranking incomplete
    eng, state = engine(pool, by_fill({1: 1, 3: 1, 4: 0, 5: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "dave", "dave/d", make_adapter(tmp_path / "d", fill=5), 50)
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "carol", "carol/x", make_adapter(tmp_path / "c", fill=3), 150)
    run(tmp_path, chain_path, flaky, eng, pool, state, 200)
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=4), 300)
    run(tmp_path, chain_path, flaky, eng, pool, state, 400)
    assert len(state.ghosts) == 1 and state.records == []
    flaky.down = set()
    assert 3 not in run(tmp_path, chain_path, flaky, eng, pool, state, 1100)


def test_a_copy_published_late_counts_from_when_it_was_read(world):
    tmp_path, chain_path, hub, pool = world
    hiding = Flaky(hub.root)
    hiding.hidden = {"carol/x"}  # carol keeps the copy private
    eng, state = engine(pool, by_fill({1: 1, 3: 1, 4: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "carol", "carol/x", make_adapter(tmp_path / "c", fill=3), 150)
    assert run(tmp_path, chain_path, hiding, eng, pool, state, 200) == {1: 1.0}
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=4), 300)
    run(tmp_path, chain_path, hiding, eng, pool, state, 400)
    hiding.hidden = set()  # published once alice has moved on
    assert run(tmp_path, chain_path, hiding, eng, pool, state, 1100) == {1: 1.0}
    assert state.first_block("carol", key_of(chain_path, "carol")) == 1100


def test_a_download_outage_fails_no_one(world):
    tmp_path, chain_path, hub, pool = world
    flaky, state = Flaky(hub.root), validator.State(tmp_path / "state.json")
    eng = engine(pool, by_fill({1: 1, 2: 0, 3: 2}))
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)
    final = run(tmp_path, chain_path, flaky, eng, pool, state, 250)
    flaky.slow = {"alice/a", "bob/b", "carol/c"}  # downloads fail all round; reads still work
    run(tmp_path, chain_path, flaky, eng, pool, state, 1100)
    submit(chain_path, hub, "carol", "carol/c", make_adapter(tmp_path / "c", fill=3), 1120)  # read fine at 1150
    for block in (1150, 1100 + SMALL.max_retry_blocks + 10, 1990):
        assert run(tmp_path, chain_path, flaky, eng, pool, state, block) == final
    assert state.failures == {}


def test_problems_on_this_machine_never_count_against_a_miner(world, monkeypatch):
    tmp_path, chain_path, hub, pool = world
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    run(tmp_path, chain_path, hub, engine(pool), pool, state, 110)  # the base model is scored; alice is not read yet
    real = validator.prompt.build

    def unreadable(document, max_pages):
        raise OSError("Input/output error")
    monkeypatch.setattr(validator.prompt, "build", unreadable)
    for block in (200, 200 + SMALL.max_retry_blocks + 10):
        assert run(tmp_path, chain_path, hub, engine(pool), pool, state, block) == {}
    assert state.failures == {} and state.results.keys() == {validator.BASE}
    monkeypatch.setattr(validator.prompt, "build", real)
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 900) == {1: 1.0}


def test_trials_keep_their_own_state(world, monkeypatch):
    tmp_path, chain_path, hub, pool = world
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    manifest = tmp_path / "pool" / "manifests" / "test.jsonl"
    created = []
    monkeypatch.setattr(validator.chains, "BittensorChain", lambda *a, **k: created.append(a) or FakeChain(chain_path))
    assert validator.main(["--netuid", "1", "--benchmark", str(manifest), "--local-hub", str(hub.root),
                           "--echo-engine", "--dry-run", "--once"]) == 0
    assert (tmp_path / ".pecunia" / "validator" / "finney-1-dry-run" / "state.json").exists()
    assert not (tmp_path / ".pecunia" / "validator" / "finney-1").exists()


def test_a_record_replaced_as_a_round_starts_is_still_kept_as_a_ghost(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 1, 3: 1, 4: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "carol", "carol/x", make_adapter(tmp_path / "c", fill=3), 150)  # a nudged copy
    assert run(tmp_path, chain_path, hub, eng, pool, state, 200) == {1: 1.0}
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=4), 1050)  # just before round 1
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == {1: 1.0} and len(state.ghosts) == 1


def test_a_full_disk_never_fails_a_miner(world):
    tmp_path, chain_path, hub, pool = world
    flaky, state = Flaky(hub.root), validator.State(tmp_path / "state.json")
    flaky.full = {"alice/a"}  # alice's download hits a full disk; bob's goes through
    eng = engine(pool, by_fill({1: 0, 2: 1, 3: 2}))
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)
    run(tmp_path, chain_path, flaky, eng, pool, state, 300)
    submit(chain_path, hub, "carol", "carol/c", make_adapter(tmp_path / "c", fill=3), 400)  # downloads keep working
    for block in (450, 300 + SMALL.max_retry_blocks + 10):
        run(tmp_path, chain_path, flaky, eng, pool, state, block)
    assert state.failures == {}
    flaky.full = set()
    assert run(tmp_path, chain_path, flaky, eng, pool, state, 990) == {1: 1.0}


def test_ownership_counts_from_the_commitment_even_when_read_late(world):
    tmp_path, chain_path, hub, pool = world
    hiding = Flaky(hub.root)
    hiding.hidden = {"alice/x"}  # alice's publish failed: her first read gets 401
    eng, state = engine(pool, by_fill({1: 0, 2: 1})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 50)
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    run(tmp_path, chain_path, hiding, eng, pool, state, 130)
    hiding.hidden = set()  # alice publishes at 140; carol copies the weights exactly at 150
    submit(chain_path, hub, "carol", "carol/x", tmp_path / "x", 150)
    run(tmp_path, chain_path, hiding, eng, pool, state, 160)  # alice's read now works: it ranks from 160
    weights_sha = sha256_file(tmp_path / "x" / "adapter_model.safetensors")
    assert state.origin[weights_sha] == [100, "alice"]  # but the weights are hers, from her commitment
    # Carol's copy ranks before alice, but it is alice's package: it does not stand in her way, and she is paid
    # for what it adds to bob's. A copy shows the package could be read from block 150, so that is where she ranks.
    paid = run(tmp_path, chain_path, hiding, eng, pool, state, 1100)
    assert state.first_block("carol", key_of(chain_path, "carol")) < state.first_block("alice", key_of(chain_path, "alice"))
    assert set(paid) == {1, 2} and state.records == sorted(
        f"{hotkey}|{state.resolved[key_of(chain_path, hotkey)]['package']}" for hotkey in ("alice", "bob"))


def test_a_copy_is_not_paid_when_the_owner_of_the_weights_has_left(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 0, 3: 0})), validator.State(tmp_path / "state.json")
    at(chain_path, 0, owner_uid=4)
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/x", tmp_path / "x", 150)     # an exact copy of alice's package
    assert run(tmp_path, chain_path, hub, eng, pool, state, 200) == {1: 1.0}
    deregister(chain_path, "alice")                                  # her record stays as a ghost, unpaid
    submit(chain_path, hub, "carol", "carol/n", make_adapter(tmp_path / "n", fill=3), 300)   # a nudged copy
    assert run(tmp_path, chain_path, hub, eng, pool, state, 400) == {}     # nobody beat it, and copies are not paid
    assert run(tmp_path, chain_path, hub, eng, pool, state, 1100) == {}


def test_the_subnet_owners_uids_are_never_weighted(world):
    tmp_path, chain_path, hub, pool = world
    eng, state = engine(pool, by_fill({1: 0, 2: 1, 3: 2})), validator.State(tmp_path / "state.json")
    at(chain_path, 0, owner_uid=4, owner_coldkey_uids=[3])
    submit(chain_path, hub, "carol", "carol/c", make_adapter(tmp_path / "c", fill=3), 100)  # a uid on the owner's coldkey
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 150)
    submit(chain_path, hub, "dave", "dave/d", make_adapter(tmp_path / "d", fill=1), 200)    # the owner's hotkey, best
    assert run(tmp_path, chain_path, hub, eng, pool, state, 300) == {2: 1.0}  # their records raise the bar, unpaid
    assert len(state.records) == 3 and state.settled == {"bob": 1.0}
    deregister(chain_path, "bob")
    assert run(tmp_path, chain_path, hub, eng, pool, state, 400) == {}       # and nothing falls back to them


def test_a_page_image_that_cannot_be_read_never_counts_against_a_miner(world, monkeypatch):
    tmp_path, chain_path, hub, pool = world
    from pecunia.inference import BenchmarkUnreadable
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    run(tmp_path, chain_path, hub, engine(pool), pool, state, 110)  # the base model is scored
    broken = EchoEngine(lambda adapter, request: (_ for _ in ()).throw(BenchmarkUnreadable("Input/output error")))
    assert run(tmp_path, chain_path, hub, broken, pool, state, 200) == {}
    assert state.failures == {} and state.results.keys() == {validator.BASE}
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 300) == {1: 1.0}


def test_a_commitment_replaced_during_a_long_pass_is_still_noted(world):
    tmp_path, chain_path, hub, pool = world
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 50)
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    chain = at(chain_path, 130)

    def slow(adapter_dir):  # while bob's adapter runs, carol copies alice's x and alice moves on
        if fill_of(adapter_dir) == 2 and chain.data["block"] == 130:
            chain.data["block"] = 160
            chain.data["commitments"]["carol"] = {"data": Submission.of(
                "carol/x", hub.upload(tmp_path / "x", "carol/x"),
                sha256_file(tmp_path / "x" / "adapter_model.safetensors"), "carol").encode(), "block": 140}
        return 1 if fill_of(adapter_dir) == 2 else 0

    validator.step(chain, hub, engine(pool, slow), SMALL, 1, pool, state, tmp_path / "work")
    weights_sha = sha256_file(tmp_path / "x" / "adapter_model.safetensors")
    assert state.origin[weights_sha] == [100, "alice"]


def test_a_private_first_commitment_holds_nothing_back(world):
    tmp_path, chain_path, hub, pool = world
    hiding = Flaky(hub.root)
    hiding.hidden = {"bob/b"}  # bob, a newcomer, never makes his repo public
    eng, state = engine(pool, by_fill({1: 2, 2: 0, 4: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    assert run(tmp_path, chain_path, hiding, eng, pool, state, 150) == {1: 1.0}
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 160)
    submit(chain_path, hub, "dave", "dave/d", make_adapter(tmp_path / "d", fill=4), 200)  # better than alice's
    assert set(run(tmp_path, chain_path, hiding, eng, pool, state, 300)) == {1, 4}


def test_a_package_replaced_during_a_pass_is_not_evaluated(world):
    tmp_path, chain_path, hub, pool = world
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 50)
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    chain = at(chain_path, 150)
    revision = hub.upload(make_adapter(tmp_path / "y", fill=3), "alice/y")

    def replacing(adapter_dir):  # while bob's adapter runs, alice replaces x, and time passes
        if fill_of(adapter_dir) == 2 and chain.data["block"] == 150:
            chain.data["block"] = 300
            chain.data["commitments"]["alice"] = {"data": Submission.of(
                "alice/y", revision, sha256_file(tmp_path / "y" / "adapter_model.safetensors"), "alice").encode(),
                "block": 160}
        return 0

    validator.step(chain, hub, engine(pool, replacing), SMALL, 1, pool, state, tmp_path / "work")
    from pecunia.adapter import check
    assert check(tmp_path / "x", CONTRACT)["package"] not in state.results  # replaced before its turn
    assert state.evaluations("alice") == 0  # y is new to this pass: it is evaluated in the next one


def test_a_record_from_an_incomplete_round_is_kept_when_replaced_as_the_next_begins(world):
    tmp_path, chain_path, hub, pool = world
    flaky = Flaky(hub.root)
    flaky.down = {"dave/d"}  # dave's read fails all of round 0: no ranking completes
    eng, state = engine(pool, by_fill({1: 1, 3: 1, 4: 0, 5: 0})), validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "dave", "dave/d", make_adapter(tmp_path / "d", fill=5), 50)
    submit(chain_path, hub, "alice", "alice/x", make_adapter(tmp_path / "x", fill=1), 100)
    submit(chain_path, hub, "carol", "carol/x", make_adapter(tmp_path / "c", fill=3), 150)  # a nudged copy
    run(tmp_path, chain_path, flaky, eng, pool, state, 200)
    assert state.records == []
    submit(chain_path, hub, "alice", "alice/y", make_adapter(tmp_path / "y", fill=4), 1050)
    flaky.down = set()
    assert 3 not in run(tmp_path, chain_path, flaky, eng, pool, state, 1100) and len(state.ghosts) == 1


def failing(pool, wrong, fails):
    """An engine that raises fails(adapter_dir) (an exception or None) before answering."""
    good = engine(pool, wrong)

    def answer(adapter_dir, request):
        error = fails(adapter_dir)
        if error is not None:
            raise error
        return good.answer(adapter_dir, request)
    return EchoEngine(answer)


def test_a_failed_evaluation_is_tried_again_before_it_is_the_rounds_result(world):
    tmp_path, chain_path, hub, pool = world
    state, hiccups = validator.State(tmp_path / "state.json"), [RuntimeError("CUDA error: out of memory")]
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)   # the best adapter
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)       # a weaker, later one
    eng = failing(pool, by_fill({1: 0, 2: 3}),
                  lambda adapter_dir: hiccups.pop() if adapter_dir and fill_of(adapter_dir) == 1 and hiccups else None)
    assert run(tmp_path, chain_path, hub, eng, pool, state, 300) == {}       # alice waits, and so does bob after her
    assert state.results.keys() == {validator.BASE, state.resolved[key_of(chain_path, "bob")]["package"]}
    assert run(tmp_path, chain_path, hub, eng, pool, state, 325) == {1: 1.0}  # one hiccup did not cost her the round
    assert state.evaluations("alice") == 1


def test_an_evaluation_that_keeps_failing_scores_nothing_for_the_round(world):
    tmp_path, chain_path, hub, pool = world
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)
    eng = failing(pool, by_fill({1: 0, 2: 3}),
                  lambda adapter_dir: RuntimeError("boom") if adapter_dir and fill_of(adapter_dir) == 1 else None)
    blocks = [300 + 25 * n for n in range(validator.EVALUATION_ATTEMPTS)]
    for block in blocks[:-1]:
        assert run(tmp_path, chain_path, hub, eng, pool, state, block) == {}
    assert run(tmp_path, chain_path, hub, eng, pool, state, blocks[-1]) == {2: 1.0}   # then the ranking goes on
    assert "evaluation failed: boom" in outcome(state, chain_path, "alice")["error"]
    assert state.evaluations("alice") == 1                                    # and it used one of her evaluations
    assert run(tmp_path, chain_path, hub, engine(pool, by_fill({1: 0, 2: 3})), pool, state, 1100) == {1: 1.0}


def test_an_adapter_the_engine_cannot_load_scores_nothing_at_once(world):
    tmp_path, chain_path, hub, pool = world
    from pecunia.inference import AdapterRejected
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    submit(chain_path, hub, "bob", "bob/b", make_adapter(tmp_path / "b", fill=2), 200)
    eng = failing(pool, by_fill({1: 0, 2: 3}), lambda adapter_dir: AdapterRejected("the engine could not load the adapter")
                  if adapter_dir and fill_of(adapter_dir) == 1 else None)
    assert run(tmp_path, chain_path, hub, eng, pool, state, 300) == {2: 1.0}  # her own fault: nothing to wait for
    assert "could not load" in outcome(state, chain_path, "alice")["error"]


def test_an_empty_benchmark_is_refused_at_start_up(world):
    tmp_path, chain_path, hub, pool = world
    with pytest.raises(SystemExit, match="no annotated documents"):
        validator.check_pool([])
    empty = tmp_path / "pool" / "manifests" / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="no annotated documents"):
        validator.main(["--netuid", "1", "--benchmark", str(empty), "--fake-chain", str(chain_path),
                        "--local-hub", str(hub.root), "--echo-engine", "--once", "--state-dir", str(tmp_path / "s")])


def test_the_state_is_private_and_published_reports_are_not(tmp_path):
    import os
    import stat
    from pecunia import report as reports
    state = validator.State(tmp_path / "state" / "state.json")
    state.save()
    assert stat.S_IMODE(os.stat(state.path).st_mode) == 0o600
    old = os.umask(0o077)
    try:
        published = reports.LocalReports(tmp_path / "published").publish(3, "val", b"{}")
    finally:
        os.umask(old)
    assert stat.S_IMODE(os.stat(published).st_mode) == 0o644


def test_a_download_that_would_fill_the_disk_is_refused(world, monkeypatch, caplog):
    tmp_path, chain_path, hub, pool = world
    state = validator.State(tmp_path / "state.json")
    submit(chain_path, hub, "alice", "alice/a", make_adapter(tmp_path / "a", fill=1), 100)
    full = validator.shutil.disk_usage(tmp_path)._replace(free=validator.MIN_FREE_BYTES)
    monkeypatch.setattr(validator.shutil, "disk_usage", lambda path: full)
    with caplog.at_level("ERROR", logger="pecunia.validator"):
        for block in (200, 200 + SMALL.max_retry_blocks + 10):
            assert run(tmp_path, chain_path, hub, engine(pool), pool, state, block) == {}
    assert "free some space" in caplog.text and state.failures == {}      # said loudly, and nobody is blamed
    monkeypatch.undo()
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 900) == {1: 1.0}


class Watched(status.Status):
    """A status that notes every evaluation begun and every state set."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def begin(self, kind, miner, documents):
        self.seen.append((kind, miner, documents))
        super().begin(kind, miner, documents)

    def set(self, state=None, round_index=None):
        if state is not None:
            self.seen.append(state)
        return super().set(state, round_index)


def test_the_status_follows_the_pass(world, monkeypatch):
    tmp_path, chain_path, hub, pool = world
    submit(chain_path, hub, "alice", "alice/adapter", make_adapter(tmp_path / "good", fill=1), 100)
    now = Watched()
    monkeypatch.setattr(validator, "NOW", now)
    state = validator.State(tmp_path / "state.json")
    assert run(tmp_path, chain_path, hub, engine(pool), pool, state, 1200) == {1: 1.0}
    assert now.seen[:3] == [("baseline", None, len(pool)), ("exam", "alice", len(pool)), "setting_weights"]
    assert now.state == "idle" and now.job is None and now.round == 1
    assert now.last["kind"] == "exam" and now.last["miner"] == "alice" and now.last["ok"] and now.last["full"]
    assert now.last["score_micro"] > 0


def test_a_copy_of_an_earlier_package_is_not_evaluated(world, monkeypatch):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    tmp_path, chain_path, hub, pool = world
    original = random_lora(1)
    submit(chain_path, hub, "alice", "alice/adapter", lora_package(tmp_path / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}  # the same adapter, three times as strong
    submit(chain_path, hub, "bob", "bob/adapter", lora_package(tmp_path / "b", stronger, fill=2), 110)
    now, ran = Watched(), []
    monkeypatch.setattr(validator, "NOW", now)
    state = validator.State(tmp_path / "state.json")
    gate = duplicates.Gate(tmp_path / "sketches", SMALL, state.secret)
    eng = engine(pool, lambda folder: ran.append(fill_of(folder)) or {1: 1, 2: 0}[fill_of(folder)])
    assert validator.step(at(chain_path, 200), hub, eng, SMALL, 1, pool, state, tmp_path / "work",
                          gate=gate) == {1: 1.0}
    assert set(ran) == {1}   # the copy would have scored better: it never ran
    assert outcome(state, chain_path, "bob")["error"] == "a copy of a package alice committed earlier"
    assert now.last["miner"] == "bob" and now.last["refused"] == "copy" and now.last["copy_of"] == "alice"
    ran.clear()              # the next round knows it already: it is not even downloaded
    assert validator.step(at(chain_path, 1200), hub, eng, SMALL, 1, pool, state, tmp_path / "work",
                          gate=gate) == {1: 1.0}
    assert set(ran) == {1} and outcome(state, chain_path, "bob")["score"] is None


def test_the_earlier_commitment_keeps_its_package_when_it_is_downloaded_later(world, monkeypatch):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    tmp_path, chain_path, _, pool = world
    hub = Flaky(tmp_path / "hub")
    original = random_lora(2)
    submit(chain_path, hub, "alice", "alice/adapter", lora_package(tmp_path / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}
    submit(chain_path, hub, "bob", "bob/adapter", lora_package(tmp_path / "b", stronger, fill=2), 110)
    state = validator.State(tmp_path / "state.json")
    gate = duplicates.Gate(tmp_path / "sketches", SMALL, state.secret)
    eng = engine(pool, by_fill({1: 1, 2: 0}))
    monkeypatch.setattr(Flaky, "slow", {"alice/adapter"})   # alice's download fails in this pass
    validator.step(at(chain_path, 200), hub, eng, SMALL, 1, pool, state, tmp_path / "work", gate=gate)
    assert outcome(state, chain_path, "bob")["error"] is None   # nothing earlier was known: bob's package ran
    monkeypatch.setattr(Flaky, "slow", set())
    assert validator.step(at(chain_path, 300), hub, eng, SMALL, 1, pool, state, tmp_path / "work",
                          gate=gate) == {1: 1.0}
    assert outcome(state, chain_path, "bob")["error"] == "a copy of a package alice committed earlier"


def failing_sketches(monkeypatch, duplicates, fill: int) -> list:
    """Make the copy check fail for the package whose weights end in byte `fill`; returns the folders it failed on."""
    sketch, failed = duplicates.fingerprint, []

    def failing(folder, *args):
        if fill_of(folder) == fill:
            failed.append(folder)
            raise OSError("a read error")
        return sketch(folder, *args)
    monkeypatch.setattr(duplicates, "fingerprint", failing)
    return failed


def test_a_copy_check_that_fails_is_tried_again_in_the_next_pass(world, monkeypatch):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    tmp_path, chain_path, hub, pool = world
    original = random_lora(3)
    submit(chain_path, hub, "alice", "alice/adapter", lora_package(tmp_path / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}
    submit(chain_path, hub, "bob", "bob/adapter", lora_package(tmp_path / "b", stronger, fill=2), 110)
    state, ran = validator.State(tmp_path / "state.json"), []
    gate = duplicates.Gate(tmp_path / "sketches", SMALL, state.secret)
    eng = engine(pool, lambda folder: ran.append(fill_of(folder)) or {1: 1, 2: 0}[fill_of(folder)])
    failed = failing_sketches(monkeypatch, duplicates, 2)
    validator.step(at(chain_path, 200), hub, eng, SMALL, 1, pool, state, tmp_path / "work", gate=gate)
    key = key_of(chain_path, "bob")
    assert len(failed) == 1 and set(ran) == {1}                # bob's package waits: not evaluated unchecked
    assert key not in state.failures and state.resolved[key]["package"] not in state.results
    monkeypatch.undo()
    assert validator.step(at(chain_path, 300), hub, eng, SMALL, 1, pool, state, tmp_path / "work",
                          gate=gate) == {1: 1.0}
    assert set(ran) == {1}                                     # checked again: a copy, so it never ran
    assert outcome(state, chain_path, "bob")["error"] == "a copy of a package alice committed earlier"


def test_a_package_whose_copy_check_keeps_failing_is_evaluated_unchecked(world, monkeypatch):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    tmp_path, chain_path, hub, pool = world
    original = random_lora(4)
    submit(chain_path, hub, "alice", "alice/adapter", lora_package(tmp_path / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}
    submit(chain_path, hub, "bob", "bob/adapter", lora_package(tmp_path / "b", stronger, fill=2), 110)
    state, ran = validator.State(tmp_path / "state.json"), []
    gate = duplicates.Gate(tmp_path / "sketches", SMALL, state.secret)
    eng = engine(pool, lambda folder: ran.append(fill_of(folder)) or {1: 1, 2: 0}[fill_of(folder)])
    failed = failing_sketches(monkeypatch, duplicates, 2)
    for block in (200, 300, 400):
        validator.step(at(chain_path, block), hub, eng, SMALL, 1, pool, state, tmp_path / "work", gate=gate)
    assert len(failed) == validator.CHECK_ATTEMPTS == 3 and 2 in ran   # the third failure: it runs unchecked
    assert state.resolved[key_of(chain_path, "bob")]["package"] in state.prints and state.copies == {}
