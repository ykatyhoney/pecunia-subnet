"""End-to-end runs of the contract-v2 validator: a fake chain with a clock, a local hub, exams built from the
schema examples, a folder of published reports and an answer-echoing engine.

The test contract has rounds of 1,000 blocks (12 seconds each). Round r closes for submissions at block
1000 r - 50, opens at 1000 r, wants report hashes by 1000 r + 400 and settles at 1000 r + 500.
"""
import dataclasses
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from pecunia import status, exam as exams, penalties, report as reports
from pecunia.adapter import sha256_file
from pecunia.chain import FakeChain, Neuron
from pecunia.commitment import Submission
from pecunia.hub import FetchError, LocalHub
from pecunia.inference import EchoEngine, EngineFailure, Result
from tests.helpers import CONTRACT_V2, make_adapter, make_exam

ROOT = Path(__file__).resolve().parents[1]
V2 = dataclasses.replace(CONTRACT_V2, round_seconds=12_000, deadline_seconds=600, report_seconds=4_800,
                         settle_seconds=6_000, qualifier_documents=4, evidence_rounds=3, exam_anchor=None)
FIELDS = ("grand_total", "currency", "invoice_number", "invoice_date")  # blanked to make an answer worse
ANSWERS: dict = {}  # document id -> its ground truth as plain JSON, filled as exams are built
OWNER_UID = 9


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "neurons" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


miner, validator = load("miner"), load("validator")


@pytest.fixture
def world(tmp_path):
    chain = FakeChain(tmp_path / "chain.json")
    for uid, hotkey in enumerate(["alice", "bob", "carol", "dave"], 1):
        chain.add_neuron(Neuron(uid, hotkey, 0.0, False, 1))
    chain.data["owner_uid"] = OWNER_UID
    chain.save()
    return SimpleNamespace(tmp=tmp_path, chain=chain.path, hub=LocalHub(tmp_path / "hub"), exams=tmp_path / "exams",
                           store=reports.LocalReports(tmp_path / "published"),
                           state=validator.State(tmp_path / "state" / "state.json"))


def at(chain_path, block, **changes) -> FakeChain:
    chain = FakeChain(chain_path)
    chain.data.update(block=block, **changes)
    chain.save()
    return chain


def submit(w, hotkey, repo, adapter, block):
    at(w.chain, block)
    assert miner.main(["submit", str(adapter), "--repo", repo, "--wallet.hotkey", hotkey, "--contract",
                       str(ROOT / "contract-v2.json"), "--fake-chain", str(w.chain), "--local-hub", str(w.hub.root)]) == 0


def exam_for(w, round_index, contract=V2):
    exam = exams.load(make_exam(w.exams, round_index, contract), round_index, contract)
    ANSWERS.update({d.id: json.loads(json.dumps(d.gt, default=float)) for d in exam.documents})
    return exam


def fill_of(adapter_dir) -> int:
    return (Path(adapter_dir) / "adapter_model.safetensors").read_bytes()[-1]


def engine(wrong=lambda fill, document: 0, calls=None, cut=lambda fill, document: False):
    """Ground truth with wrong(fill, document) fields blanked; the base model finds nothing; cut(fill, document)
    answers are cut off. `fill` is the byte the adapter's weights are filled with, which tells adapters apart."""
    def answer(adapter_dir, request):
        fill = None if adapter_dir is None else fill_of(adapter_dir)
        if calls is not None:
            calls.append((fill, request.document_id))
        if fill is None:
            return "{}"
        if cut(fill, request.document_id):
            return Result("{", 0.0, 8192, True)
        gt = dict(ANSWERS[request.document_id])
        for field in FIELDS[:wrong(fill, request.document_id)]:
            gt[field] = None
        return json.dumps(gt)
    return EchoEngine(answer)


def by_fill(scores: dict):
    return lambda fill, document: scores[fill]


def run(w, block, eng=None, contract=V2, hub=None, chain=None, **options):
    chain = chain or at(w.chain, block)
    return validator.round_step(chain, hub or w.hub, eng or engine(), contract, 1, exams.LocalExams(w.exams), w.store,
                                w.state, **options)


def package_of(w, hotkey) -> str:
    key = next(k for k in w.state.resolved if k.startswith(f"{hotkey}|"))
    return w.state.resolved[key]["package"]


def verdict(w, hotkey) -> dict:
    return next(v for mark, v in w.state.exam["verdicts"].items() if mark.startswith(f"{hotkey}|"))


class Counting(LocalHub):
    """A hub that notes which repos were downloaded."""

    def __init__(self, root):
        super().__init__(root)
        self.downloads = []

    def download(self, submission, package, dest):
        self.downloads.append(submission.repo)
        return super().download(submission, package, dest)


class Flaky(LocalHub):
    """A hub that answers like a private repo for the repos in `hidden`."""
    hidden: set = set()

    def _check(self, submission):
        if submission.repo in self.hidden:
            raise FetchError("model info: not publicly readable (HTTP 401)", unreadable=True)

    def resolve(self, submission, hotkey, max_bytes):
        self._check(submission)
        return super().resolve(submission, hotkey, max_bytes)

    def download(self, submission, package, dest):
        self._check(submission)
        return super().download(submission, package, dest)


def test_a_round_ranks_the_packages_and_pays_the_record(world):
    w = world
    good, weaker = make_adapter(w.tmp / "good", fill=1), make_adapter(w.tmp / "weaker", fill=2)
    submit(w, "alice", "alice/adapter", good, 100)
    submit(w, "bob", "bob/adapter", weaker, 110)
    submit(w, "carol", "carol/copy", good, 120)  # the same package, committed later
    exam, calls = exam_for(w, 1), []
    assert run(w, 1500, engine(by_fill({1: 0, 2: 3}), calls)) == {1: 1.0}
    assert FakeChain(w.chain).data["weights"] == {"1": 1.0}
    assert verdict(w, "alice")["record"] and not verdict(w, "bob")["record"]
    assert package_of(w, "carol") == package_of(w, "alice")
    assert not any(mark.startswith("carol|") for mark in w.state.exam["verdicts"])   # alice's package, ranked once
    outcomes = w.state.exam["outcomes"]
    assert outcomes[package_of(w, "alice")]["full"] and not outcomes[package_of(w, "bob")]["full"]
    # the base model and alice run the whole exam, bob stops at the qualifier, carol's copy costs nothing
    assert len(calls) == 2 * len(exam.documents) + len(exam.qualifier)
    run(w, 1510, engine(by_fill({1: 0, 2: 3}), calls))
    assert len(calls) == 2 * len(exam.documents) + len(exam.qualifier)  # nothing is evaluated twice in a round
    kept = {p.name for p in (w.tmp / "state" / "packages").iterdir()}
    assert kept == {package_of(w, "alice"), package_of(w, "bob")}       # one checked copy of each package read
    report = json.loads((w.tmp / "state" / "reports" / "1.json").read_text(encoding="utf-8"))
    assert report["exam"] == exam.digest and set(report["scores"]) == {"baseline", package_of(w, "alice"),
                                                                       package_of(w, "bob")}
    # each package's exam score is in the report too, so a miner reads the number the validator worked with
    assert report["outcomes"][package_of(w, "alice")]["score"] == 1.0 and report["outcomes"]["baseline"]["score"] < 0.1
    assert w.store.fetch(1, "validator") == (w.tmp / "state" / "reports" / "1.json").read_bytes()
    assert FakeChain(w.chain).data["commitments"]["validator"]["data"].startswith("report:1:")


def test_an_improvement_is_paid_for_what_it_adds(world):
    w = world
    submit(w, "alice", "alice/first", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/better", make_adapter(w.tmp / "b", fill=2), 200)
    exam_for(w, 1)
    paid = run(w, 1500, engine(by_fill({1: 3, 2: 0})))
    assert set(paid) == {1, 2} and sum(paid.values()) == pytest.approx(1.0)
    assert verdict(w, "bob")["front"] == package_of(w, "alice")       # bob is measured against alice, not the base
    credit = {h: verdict(w, h)["credit"] for h in ("alice", "bob")}
    assert paid[1] / paid[2] == pytest.approx(credit["alice"] / credit["bob"])


def test_a_commitment_after_the_deadline_waits_a_round(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    calls = []
    assert run(w, 900, engine(calls=calls)) == {}       # round 0 has no exam here; alice's commitment is read
    submit(w, "bob", "bob/late", make_adapter(w.tmp / "b", fill=2), 960)  # ten blocks after round 1 closed
    run(w, 990, engine(calls=calls))                    # read before the exam opens, but committed too late
    assert run(w, 1500, engine(calls=calls)) == {1: 1.0}
    assert {fill for fill, _ in calls} == {None, 1}     # bob's adapter was not run in round 1
    exam_for(w, 2)
    run(w, 2500, engine(calls=calls))
    assert {fill for fill, _ in calls} == {None, 1, 2}  # it is in round 2


def test_a_repo_published_after_the_exam_opened_waits_a_round(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "carol", "carol/hidden", make_adapter(w.tmp / "c", fill=3), 120)
    hub, calls = Flaky(w.hub.root), []
    hub.hidden = {"carol/hidden"}
    exam_for(w, 1)
    run(w, 900, engine(calls=calls), hub=hub)           # carol's repo is still private
    hub.hidden = set()
    run(w, 1010, engine(calls=calls), hub=hub)          # public now, ten blocks after the exam opened
    assert run(w, 1500, engine(calls=calls), hub=hub) == {1: 1.0}
    assert 3 not in {fill for fill, _ in calls}
    exam_for(w, 2)
    run(w, 2500, engine(calls=calls), hub=hub)
    assert 3 in {fill for fill, _ in calls}
    key = next(k for k in w.state.resolved if k.startswith("carol|"))
    assert w.state.first_block("carol", key) == 1010    # and it ranks from when it could be read, not from block 120


def test_a_gain_has_to_be_proven_and_proof_adds_up_over_rounds(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 200)

    def wrong(fill, document):  # alice misses the total on the four copies of one invoice; bob misses nothing
        return 1 if fill == 1 and "de-invoice-two-vat-rates" in document else 0
    exam_for(w, 1)
    assert run(w, 1500, engine(wrong)) == {1: 1.0}
    first = verdict(w, "bob")
    assert first["delta"] > 0 and not first["record"]   # better on four documents of twenty: not yet proof
    for r in (2, 3):
        exam_for(w, r)
        paid = run(w, 1000 * r + 500, engine(wrong))
    assert verdict(w, "bob")["record"] and verdict(w, "bob")["documents"] == 60
    assert set(paid) == {1, 2} and paid[1] > paid[2]


def test_a_package_that_breaks_the_contract_earns_a_strike_and_a_cooldown(world):
    w = world
    strict = dataclasses.replace(V2, strikes_for_cooldown=1, cooldown_rounds=1)
    bad = make_adapter(w.tmp / "bad", modules=["model.visual.blocks.0.attn.qkv"])
    chain = at(w.chain, 100)
    chain.hotkey = "dave"
    revision = w.hub.upload(bad, "dave/bad")
    chain.commit(Submission.of("dave/bad", revision, sha256_file(bad / "adapter_model.safetensors"), "dave").encode())
    exam_for(w, 1, strict)
    hub = Counting(w.hub.root)
    assert run(w, 1500, contract=strict, hub=hub) == {}   # nothing beats the base model: no weights
    assert any(k.startswith("dave|") and "may not be adapted" in v for k, v in w.state.failures.items())
    assert w.state.strikes == {"dave": [[1, penalties.PACKAGE]]} and w.state.cooldowns == {"dave": 3}
    run(w, 1600, contract=strict, hub=hub)
    assert hub.downloads == ["dave/bad"]                                # caught when it was read, and fetched once

    submit(w, "dave", "dave/good", make_adapter(w.tmp / "good", fill=4), 1600)
    calls = []
    run(w, 1990, engine(calls=calls), contract=strict)               # read in time for round 2
    exam_for(w, 2, strict)
    assert run(w, 2500, engine(calls=calls), contract=strict) == {}
    assert 4 not in {fill for fill, _ in calls}                      # dave sits round 2 out
    exam_for(w, 3, strict)
    assert run(w, 3500, engine(calls=calls), contract=strict) == {4: 1.0}  # and is back in round 3


def test_cut_off_answers_are_a_strike(world):
    w = world
    submit(w, "bob", "bob/rambling", make_adapter(w.tmp / "b", fill=2), 100)
    exam = exam_for(w, 1)
    rambling = set(exam.qualifier[:1]) | {d.id for d in exam.documents[-3:]}  # more than a tenth of twenty

    run(w, 1500, engine(cut=lambda fill, document: document in rambling))
    assert w.state.strikes == {"bob": [[1, penalties.RUNAWAY]]} and w.state.cooldowns == {}
    assert w.state.exam["outcomes"][package_of(w, "bob")]["cut_off"] == len(rambling)
    assert verdict(w, "bob")["record"]  # its other answers still count


def test_a_replayed_commitment_is_a_strike_and_scores_nothing(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    chain = at(w.chain, 150)
    chain.data["commitments"]["bob"] = {"data": chain.data["commitments"]["alice"]["data"], "block": 90}  # sent first
    chain.save()
    exam_for(w, 1)
    assert run(w, 1500) == {1: 1.0}
    assert w.state.strikes == {"bob": [[1, penalties.PACKAGE]]}
    assert any(k.startswith("bob|") and "does not match the committed hash" in v for k, v in w.state.failures.items())
    exam_for(w, 2)
    run(w, 2500)
    assert w.state.strikes == {"bob": [[1, penalties.PACKAGE]]}  # the same commitment is not struck again


def test_taking_a_repo_down_after_it_was_read_changes_nothing(world):
    w = world
    submit(w, "carol", "carol/adapter", make_adapter(w.tmp / "c", fill=3), 100)
    hub, calls = Flaky(w.hub.root), []
    for r in (1, 2, 3):
        exam_for(w, r)
    run(w, 900, engine(calls=calls), hub=hub)      # read while public: the validator now holds its own copy
    hub.hidden = {"carol/adapter"}                 # private from here on, whatever the exams turn out to be
    for r in (1, 2, 3):
        assert run(w, 1000 * r + 500, engine(calls=calls), hub=hub) == {3: 1.0}
    assert sum(1 for fill, _ in calls if fill == 3) == 3 * 20   # scored in every round all the same
    assert w.state.strikes == {} and not w.state.failures


def second_validator(w, exam, block, scores, hotkey="val2"):
    """Another validator's report of the round: published, with its hash committed at `block`."""
    body = reports.build(round_index=exam.round, exam_digest=exam.digest, contract_version=V2.version, hotkey=hotkey,
                         scores=scores, outcomes={}, entries={}, ledger={}, strikes={}, cooldowns={})
    data = reports.encode(body)
    chain = at(w.chain, block)
    chain.hotkey = hotkey
    chain.commit(reports.commitment(exam.round, reports.digest(data)))
    w.store.publish(exam.round, hotkey, data)


def two_validators(w):
    chain = FakeChain(w.chain)
    chain.add_neuron(Neuron(10, "validator", 100.0, True, 1))
    chain.add_neuron(Neuron(11, "val2", 1000.0, True, 1))
    chain.add_neuron(Neuron(12, "nobody", 5000.0, False, 1))  # much stake, no validator permit


def results_of(w, round_index) -> dict:
    return json.loads((w.tmp / "state" / "rounds" / str(round_index) / "results.json").read_text())["scores"]


def test_the_rounds_results_are_the_median_of_the_published_reports(world):
    w = world
    two_validators(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1)
    assert run(w, 1300) == {}                               # evaluated and committed; nothing is settled yet
    assert not w.store.fetch(1, "validator")                # and not published before the report time
    alice = package_of(w, "alice")
    own = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / f"{alice}.json").read_text())
    base = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / "baseline.json").read_text())
    second_validator(w, exam, 1350, {alice: {d: s - 0.01 for d, s in own.items()}, "baseline": base})
    second_validator(w, exam, 1360, {alice: dict.fromkeys(own, 0.0)}, hotkey="nobody")  # no permit: not counted
    assert run(w, 1500) == {1: 1.0}
    results = results_of(w, 1)
    assert results[alice] == pytest.approx({d: s - 0.01 for d, s in own.items()})  # val2 holds most of the stake
    assert results["baseline"] == pytest.approx(base, abs=1e-6) and w.state.exam["disputed"] == {}  # reports round


def test_a_validator_far_from_the_results_disputes_and_uses_its_own(world, caplog):
    w = world
    two_validators(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1)
    run(w, 1300)
    alice = package_of(w, "alice")
    own = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / f"{alice}.json").read_text())
    base = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / "baseline.json").read_text())
    second_validator(w, exam, 1350, {alice: dict.fromkeys(own, 0.0), "baseline": base})  # alice got all wrong?
    with caplog.at_level("WARNING", logger="pecunia.validator"):
        assert run(w, 1500) == {1: 1.0}
    assert "dispute" in caplog.text and alice in w.state.exam["disputed"]
    assert results_of(w, 1)[alice] == pytest.approx(own)


def test_a_report_committed_after_the_report_time_is_ignored(world):
    w = world
    two_validators(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1)
    run(w, 1300)
    alice = package_of(w, "alice")
    own = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / f"{alice}.json").read_text())
    second_validator(w, exam, 1450, {alice: {d: s - 0.01 for d, s in own.items()}})  # hash on chain too late
    run(w, 1500)
    assert results_of(w, 1)[alice] == pytest.approx(own)


def test_weights_switch_at_the_settle_time(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    assert run(w, 1500, engine(by_fill({1: 3, 2: 0}))) == {1: 1.0}
    submit(w, "bob", "bob/better", make_adapter(w.tmp / "b", fill=2), 1600)
    run(w, 1990, engine(by_fill({1: 3, 2: 0})))
    exam_for(w, 2)
    assert run(w, 2100, engine(by_fill({1: 3, 2: 0}))) == {1: 1.0}   # evaluated, but round 1's weights stay
    assert run(w, 2450, engine(by_fill({1: 3, 2: 0}))) == {1: 1.0}   # published, not settled
    paid = run(w, 2500, engine(by_fill({1: 3, 2: 0})))
    assert set(paid) == {1, 2} and FakeChain(w.chain).data["weights"].keys() == {"1", "2"}


def test_without_an_exam_the_last_weights_stay(world, caplog):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    assert run(w, 1500) == {1: 1.0}
    with caplog.at_level("INFO", logger="pecunia.validator"):
        assert run(w, 2500) == {1: 1.0}   # round 2 has no exam on this machine
    assert "no exam here yet" in caplog.text
    folder = make_exam(w.exams, 3, V2)
    (folder / "exam.json").write_text("{}")
    with caplog.at_level("ERROR", logger="pecunia.validator"):
        assert run(w, 3500) == {1: 1.0}   # round 3's exam is broken: the owner's problem, not a miner's
    assert "the exam is not usable" in caplog.text


def test_a_round_is_picked_up_where_it_stopped(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 200)
    exam, calls, died = exam_for(w, 1), [], []

    def answer(adapter_dir, request):
        fill = None if adapter_dir is None else fill_of(adapter_dir)
        if fill == 2 and not died:
            died.append(True)
            raise EngineFailure("vLLM engine died")
        calls.append(fill)
        return "{}" if fill is None else json.dumps(ANSWERS[request.document_id])
    with pytest.raises(EngineFailure):
        run(w, 1500, EchoEngine(answer))
    assert calls.count(1) == len(exam.documents) and 2 not in calls
    assert run(w, 1510, EchoEngine(answer)) == {1: 1.0}                 # the restarted validator goes on with bob
    assert calls.count(1) == calls.count(None) == len(exam.documents)    # and does not run alice again
    assert calls.count(2) == len(exam.documents)


def test_a_replaced_record_keeps_earning_and_stays_the_bar(world):
    w = world
    submit(w, "alice", "alice/first", make_adapter(w.tmp / "a1", fill=1), 100)
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 200)   # a rival from the record's time
    answers = engine(by_fill({1: 2, 2: 3, 5: 0}))
    exam_for(w, 1)
    assert run(w, 1500, answers) == {1: 1.0}
    first = package_of(w, "alice")
    submit(w, "alice", "alice/second", make_adapter(w.tmp / "a2", fill=5), 1600)
    run(w, 1990, answers)
    exam_for(w, 2)
    assert run(w, 2500, answers) == {1: 1.0}
    assert len(w.state.ghosts) == 1                                       # the first record is kept as a ghost
    verdicts = w.state.exam["verdicts"]
    second = next(m for m in verdicts if m.startswith("alice|") and not m.endswith(first))
    assert verdicts[f"alice|{first}"]["record"] and verdicts[second]["record"]
    assert verdicts[second]["front"] == first                             # the new package is paid for its gain only
    assert (w.tmp / "state" / "packages" / first).is_dir()                # and the record's package is kept


def test_a_record_is_scored_from_the_kept_copy_when_its_repo_is_gone(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    for r in (1, 2):
        exam_for(w, r)
        assert run(w, 1000 * r + 500) == {1: 1.0}
    shutil.rmtree(w.hub.root / "alice")   # the repo disappears from the hub
    exam_for(w, 3)
    assert run(w, 3500) == {1: 1.0}
    assert w.state.exam["outcomes"][package_of(w, "alice")]["error"] is None and not w.state.failures


def test_the_reference_can_be_an_adapter_the_contract_names(world):
    w = world
    reference = make_adapter(w.tmp / "reference", fill=9)
    revision = w.hub.upload(reference, "owner/baseline")
    named = dataclasses.replace(V2, baseline={"repo": "owner/baseline", "revision": revision,
                                              "sha256": sha256_file(reference / "adapter_model.safetensors")})
    submit(w, "alice", "alice/no-better", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/better", make_adapter(w.tmp / "b", fill=2), 200)
    exam, calls = exam_for(w, 1, named), []
    assert run(w, 1500, engine(by_fill({9: 2, 1: 2, 2: 0}), calls), contract=named) == {2: 1.0}
    assert not verdict(w, "alice")["record"]            # as good as the reference is not progress
    assert None not in {fill for fill, _ in calls}      # the bare base model is not run when a reference is named
    assert sum(1 for fill, _ in calls if fill == 9) == len(exam.documents)


def test_the_subnet_owners_uids_are_never_weighted(world):
    w = world
    at(w.chain, 0, owner_coldkey_uids=[2])
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/better", make_adapter(w.tmp / "b", fill=2), 200)    # a uid on the owner's coldkey
    exam_for(w, 1)
    assert run(w, 1500, engine(by_fill({1: 2, 2: 0}))) == {1: 1.0}
    assert verdict(w, "bob")["record"] and w.state.settled == {"alice": 1.0}


def test_an_auditing_validator_runs_a_part_of_the_exam(world):
    w = world
    two_validators(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam, calls = exam_for(w, 1), []
    run(w, 1300, engine(calls=calls), audit=True)
    sample = {document for _, document in calls}
    assert 2 <= len(sample) < len(exam.documents) and len(calls) == 2 * len(sample)  # the same part for all packages
    alice = package_of(w, "alice")
    second_validator(w, exam, 1350, {"baseline": {d.id: 0.03 for d in exam.documents},
                                     alice: {d.id: 1.0 for d in exam.documents}})
    assert run(w, 1500, engine(calls=calls), audit=True) == {1: 1.0}
    assert len(results_of(w, 1)[alice]) == len(exam.documents)   # the results cover what the other validator ran
    assert verdict(w, "alice")["documents"] == len(exam.documents)


def test_a_dry_run_sets_and_commits_nothing(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    assert run(w, 1500, dry_run=True) == {1: 1.0}
    data = FakeChain(w.chain).data
    assert data["weights"] == {} and "validator" not in data["commitments"]


def test_validator_cli_single_pass_under_contract_v2(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a"), 100)
    exam_for(w, 1)
    contract_file = w.tmp / "contract-v2-test.json"
    contract_file.write_text(json.dumps(dataclasses.asdict(V2)), encoding="utf-8")
    at(w.chain, 1500)
    args = ["--contract", str(contract_file), "--fake-chain", str(w.chain), "--local-hub", str(w.hub.root),
            "--echo-engine", "--once", "--state-dir", str(w.tmp / "cli-state")]
    with pytest.raises(SystemExit):   # contract-v2 reads exams, not a benchmark
        validator.main(["--netuid", "1", *args])
    assert validator.main(["--netuid", "1", "--exams", str(w.exams), *args]) == 0
    assert FakeChain(w.chain).data["weights"] == {"1": 1.0}
    assert (w.tmp / "cli-state" / "published" / "1" / "validator.json").is_file()


def test_the_miner_is_told_its_round_and_what_validators_published(world, capsys):
    w = world
    v2 = ["--contract", str(ROOT / "contract-v2.json"), "--fake-chain", str(w.chain), "--local-hub", str(w.hub.root)]
    day = CONTRACT_V2.round_seconds // 12                       # blocks per round under the shipped contract
    at(w.chain, 3 * day + 100)
    assert miner.main(["submit", str(make_adapter(w.tmp / "a", fill=1)), "--repo", "alice/adapter",
                       "--wallet.hotkey", "alice", *v2]) == 0
    assert "it takes part from round 4" in capsys.readouterr().out
    at(w.chain, 4 * day - 20)                                   # twenty blocks before round 4 opens: too late for it
    assert miner.main(["status", "--wallet.hotkey", "alice", *v2]) == 0
    out = capsys.readouterr().out
    assert "it takes part from round 4" in out and "next deadline" in out and "(round 5)" in out

    body = reports.build(round_index=4, exam_digest="e" * 64, contract_version="contract-v2", hotkey="validator",
                         scores={"p1": {"d1": 0.5, "d2": 1.0}}, outcomes={"p1": {"full": False, "error": None}},
                         entries={"alice": {"package": "p1", "block": 100}}, ledger={},
                         strikes={"alice": [[4, "runaway"]]}, cooldowns={"alice": 8})
    w.store.publish(4, "validator", reports.encode(body))
    assert miner.main(["status", "--wallet.hotkey", "alice", "--reports", str(w.store.root), *v2]) == 0
    out = capsys.readouterr().out
    assert "mean score 0.7500 on 2 documents (stopped at the qualifier)" in out
    assert "runaway" in out and "in cooldown until round 8" in out
    body["outcomes"]["p1"]["score"] = 0.8                       # validators publish their exam score: weighted by part
    w.store.publish(4, "validator", reports.encode(body))
    assert miner.main(["status", "--wallet.hotkey", "alice", "--reports", str(w.store.root), *v2]) == 0
    assert "exam score 0.8000 on 2 documents (stopped at the qualifier)" in capsys.readouterr().out
    assert miner.main(["status", "--wallet.hotkey", "bob", "--reports", str(w.store.root), *v2]) == 0
    assert "did not take part" in capsys.readouterr().out


def test_evaluate_under_contract_v2_needs_an_exam(world):
    w = world
    with pytest.raises(SystemExit):
        miner.main(["evaluate", str(make_adapter(w.tmp / "a")), "--contract", str(ROOT / "contract-v2.json"),
                    "--benchmark", "pool.jsonl", "--model-dir", "models/x"])


def test_a_read_that_fails_for_no_fault_of_the_miner_is_tried_again(world):
    w = world
    submit(w, "carol", "carol/adapter", make_adapter(w.tmp / "c", fill=3), 100)

    class Odd(LocalHub):
        broken = True

        def resolve(self, submission, hotkey, max_bytes):
            if self.broken:
                raise FetchError("model info: Hugging Face answered HTTP 418", status=418)
            return super().resolve(submission, hotkey, max_bytes)
    hub = Odd(w.hub.root)
    for r in (1, 2):
        exam_for(w, r)
    assert run(w, 1500, hub=hub) == {}
    assert w.state.strikes == {} and not w.state.failures   # no strike, and nothing that lasts
    hub.broken = False
    run(w, 1600, hub=hub)                                   # read on the next pass, in time for round 2
    assert run(w, 2500, hub=hub) == {3: 1.0}


def test_the_two_contracts_never_share_a_state(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a"), 100)
    exam_for(w, 1)
    contract_file = w.tmp / "contract-v2-test.json"
    contract_file.write_text(json.dumps(dataclasses.asdict(V2)), encoding="utf-8")
    at(w.chain, 1500)
    common = ["--netuid", "1", "--fake-chain", str(w.chain), "--local-hub", str(w.hub.root), "--echo-engine", "--once",
              "--state-dir", str(w.tmp / "shared")]
    rounds_args = ["--contract", str(contract_file), "--exams", str(w.exams), *common]
    assert validator.main(rounds_args) == 0
    from tests.helpers import make_pool
    with pytest.raises(SystemExit):   # a contract-v1 validator on the state of a contract-v2 one
        validator.main(["--benchmark", str(make_pool(w.tmp / "pool")), *common])
    another = dataclasses.replace(V2, base_revision="f" * 40)   # another base model: another season
    contract_file.write_text(json.dumps(dataclasses.asdict(another)), encoding="utf-8")
    with pytest.raises(SystemExit):
        validator.main(rounds_args)
    easier = dataclasses.replace(V2, record_margin=0.001)       # a changed parameter keeps the season
    contract_file.write_text(json.dumps(dataclasses.asdict(easier)), encoding="utf-8")
    assert validator.main(rounds_args) == 0


def test_a_cooldown_does_not_stop_a_record_from_being_scored(world):
    w = world
    strict = dataclasses.replace(V2, strikes_for_cooldown=1, cooldown_rounds=2)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1, strict)
    rambling = {d.id for d in exam.documents[-3:]}   # the record's own answers are cut off: a strike and a cooldown
    assert run(w, 1500, engine(cut=lambda fill, document: document in rambling), contract=strict) == {1: 1.0}
    assert w.state.cooldowns == {"alice": 4}
    exam_for(w, 2, strict)
    calls = []
    assert run(w, 2500, engine(calls=calls), contract=strict) == {1: 1.0}
    assert 1 in {fill for fill, _ in calls}          # the record she holds is scored in round 2 all the same


class Slow(LocalHub):
    """A hub whose downloads time out for the repos in `slow`."""
    slow: set = set()

    def download(self, submission, package, dest):
        if submission.repo in self.slow:
            raise FetchError("download of adapter_model.safetensors: ReadTimeout: timed out", transient=True)
        return super().download(submission, package, dest)


def test_a_package_that_could_not_be_copied_before_the_exam_opened_waits_a_round(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 200)
    hub, calls = Slow(w.hub.root), []
    hub.slow = {"bob/adapter"}
    for r in (1, 2):
        exam_for(w, r)
    answers = engine(by_fill({1: 3, 2: 0}), calls)
    run(w, 900, answers, hub=hub)                      # bob's commitment is read, but its files do not arrive
    hub.slow = set()
    run(w, 1100, answers, hub=hub)                     # they do now, a hundred blocks after the exam opened
    assert run(w, 1500, answers, hub=hub) == {1: 1.0}
    assert 2 not in {fill for fill, _ in calls} and w.state.strikes == {}   # nobody's fault, and not in round 1
    assert set(run(w, 2500, answers, hub=hub)) == {1, 2}


def test_evaluation_stops_at_the_report_time(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 200)
    exam_for(w, 1)
    run(w, 900)                                        # both are read before the exam opens
    chain, calls = at(w.chain, 1100), []

    def answer(adapter_dir, request):
        fill = None if adapter_dir is None else fill_of(adapter_dir)
        calls.append(fill)
        if fill == 1:
            chain.data["block"] = 1400                 # alice's evaluation runs into the report time
        return "{}" if fill is None else json.dumps(ANSWERS[request.document_id])
    run(w, 1100, EchoEngine(answer), chain=chain)
    assert 2 not in calls and w.state.exam["reported"]             # bob is left out, and the report is not late
    assert FakeChain(w.chain).data["commitments"]["validator"]["block"] == 1400
    report = json.loads((w.tmp / "state" / "reports" / "1.json").read_text(encoding="utf-8"))
    assert package_of(w, "alice") in report["scores"] and package_of(w, "bob") not in report["scores"]
    assert run(w, 1500, EchoEngine(answer)) == {1: 1.0} and 2 not in calls


def test_the_report_is_on_chain_in_time_when_packages_take_long(world):
    w = world
    for n, hotkey in enumerate(["alice", "bob", "carol", "dave"], 1):
        submit(w, hotkey, f"{hotkey}/adapter", make_adapter(w.tmp / hotkey, fill=n), 100 + 10 * n)
    exam_for(w, 1)
    run(w, 900)
    chain, seen = at(w.chain, 1010), set()

    def answer(adapter_dir, request):                    # every document takes six blocks: 120 blocks a package
        chain.data["block"] += 6
        seen.add(None if adapter_dir is None else fill_of(adapter_dir))
        return "{}" if adapter_dir is None else json.dumps(ANSWERS[request.document_id])
    run(w, 1010, EchoEngine(answer), chain=chain)
    assert seen == {None, 1, 2}                          # the third package could not be done by block 1400
    assert FakeChain(w.chain).data["commitments"]["validator"]["block"] == 1370


def test_a_validator_that_starts_after_the_report_time_still_evaluates_everything(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 200)
    exam_for(w, 1)
    assert set(run(w, 1450, engine(by_fill({1: 3, 2: 0})))) == set()      # reported and published, not yet settled
    assert set(run(w, 1500, engine(by_fill({1: 3, 2: 0})))) == {1, 2}


def test_an_engine_error_is_tried_again_and_is_never_a_strike(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    failures = []

    def answer(adapter_dir, request):
        if adapter_dir is not None and len(failures) < 2:
            failures.append(True)
            raise RuntimeError("CUDA out of memory")
        return "{}" if adapter_dir is None else json.dumps(ANSWERS[request.document_id])
    run(w, 1100, EchoEngine(answer))
    assert w.state.exam["reported"] is None and package_of(w, "alice") not in w.state.exam["outcomes"]
    run(w, 1110, EchoEngine(answer))
    run(w, 1120, EchoEngine(answer))                    # the third try works
    assert w.state.exam["outcomes"][package_of(w, "alice")]["error"] is None and w.state.strikes == {}
    assert run(w, 1500, EchoEngine(answer)) == {1: 1.0}


def test_an_evaluation_that_keeps_failing_scores_nothing_but_is_no_strike(world, monkeypatch):
    w = world
    monkeypatch.setattr(validator, "EVALUATION_ATTEMPTS", 2)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)

    def answer(adapter_dir, request):
        if adapter_dir is not None:
            raise RuntimeError("CUDA out of memory")
        return "{}"
    run(w, 1100, EchoEngine(answer))
    run(w, 1110, EchoEngine(answer))
    assert "evaluation failed" in w.state.exam["outcomes"][package_of(w, "alice")]["error"]
    assert run(w, 1500, EchoEngine(answer)) == {} and w.state.strikes == {} and not w.state.failures


def test_an_adapter_the_engine_cannot_load_is_struck_once_and_not_run_again(world):
    from pecunia.inference import AdapterRejected
    w = world
    submit(w, "dave", "dave/odd", make_adapter(w.tmp / "d", fill=4), 100)
    for r in (1, 2):
        exam_for(w, r)
    loads = []

    class Refusing(EchoEngine):
        def run(self, adapter_dir, requests):
            if adapter_dir is not None:
                loads.append(adapter_dir)
                raise AdapterRejected("the engine could not load the adapter: bad tensor")
            return super().run(adapter_dir, requests)
    eng = Refusing(lambda adapter_dir, request: "{}")
    assert run(w, 1500, eng) == {}
    assert w.state.strikes == {"dave": [[1, penalties.REJECTED]]}
    run(w, 2500, eng)
    assert len(loads) == 1 and w.state.strikes == {"dave": [[1, penalties.REJECTED]]}   # out until dave commits again


def test_a_package_that_keeps_running_away_is_struck_every_round_and_then_sits_out(world):
    w = world
    submit(w, "bob", "bob/rambling", make_adapter(w.tmp / "b", fill=2), 100)
    answers, calls = None, []
    for r in (1, 2, 3):
        exam = exam_for(w, r)
        rambling = {d.id for d in exam.documents}
        answers = engine(calls=calls, cut=lambda fill, document, rambling=rambling: document in rambling)
        run(w, 1000 * r + 500, answers)
    assert w.state.strikes == {"bob": [[1, penalties.RUNAWAY], [2, penalties.RUNAWAY]]}
    assert w.state.cooldowns == {"bob": 6}
    assert {document.split("-")[0] for fill, document in calls if fill == 2} == {"r1", "r2"}   # not run in round 3


def test_an_unproven_front_that_is_not_scored_does_not_stand_in_the_way(world, monkeypatch):
    w = world
    monkeypatch.setattr(validator, "EVALUATION_ATTEMPTS", 1)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)

    def wrong(fill, document):   # alice is right on one document only: ahead of the base model, but no proof
        return 0 if fill == 2 or document.endswith("de-invoice-two-vat-rates-0") else 4

    def answer(adapter_dir, request, broken=frozenset()):
        fill = None if adapter_dir is None else fill_of(adapter_dir)
        if fill in broken:
            raise RuntimeError("CUDA out of memory")
        if fill is None:
            return "{}"
        gt = dict(ANSWERS[request.document_id])
        if wrong(fill, request.document_id):
            gt = dict.fromkeys(gt) | {"schema_version": "invoice-v1", "document_type": gt["document_type"],
                                      "line_items": [], "tax_breakdown": [],
                                      "supplier": dict.fromkeys(gt["supplier"]), "customer": dict.fromkeys(gt["customer"])}
        return json.dumps(gt)
    exam_for(w, 1)
    assert run(w, 1500, EchoEngine(answer)) == {}
    assert verdict(w, "alice")["delta"] > 0 and not verdict(w, "alice")["record"]    # the front, unproven
    submit(w, "bob", "bob/better", make_adapter(w.tmp / "b", fill=2), 1600)
    run(w, 1990, EchoEngine(answer))
    exam_for(w, 2)
    broken = EchoEngine(lambda adapter_dir, request: answer(adapter_dir, request, broken={1}))
    assert run(w, 2500, broken) == {2: 1.0}             # alice has no score in round 2: bob is measured without her
    assert verdict(w, "bob")["front"] == "baseline"


def test_recommitting_a_record_does_not_make_it_fresh_again(world):
    w = world
    submit(w, "alice", "alice/first", make_adapter(w.tmp / "a1", fill=1), 100)
    answers = engine(by_fill({1: 0, 5: 0}))             # the re-saved copy behaves exactly like the original
    exam_for(w, 1)
    assert run(w, 1500, answers) == {1: 1.0}
    first = package_of(w, "alice")
    submit(w, "alice", "alice/resaved", make_adapter(w.tmp / "a2", fill=5), 1600)
    run(w, 1990, answers)
    exam_for(w, 2)
    assert run(w, 2500, answers) == {1: 1.0}
    verdicts = w.state.exam["verdicts"]
    resaved = next(m for m in verdicts if m.startswith("alice|") and not m.endswith(first))
    assert verdicts[f"alice|{first}"]["record"] and not verdicts[resaved]["record"]
    assert w.state.ledger == {f"alice|{first}": 1}       # the record keeps its age; the copy is no new record


def test_a_report_republished_by_another_validator_is_not_counted_twice(world):
    w = world
    two_validators(w)
    chain = FakeChain(w.chain)
    chain.add_neuron(Neuron(13, "val3", 2000.0, True, 1))
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1)
    run(w, 1300)
    alice = package_of(w, "alice")
    own = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / f"{alice}.json").read_text())
    base = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / "baseline.json").read_text())
    second_validator(w, exam, 1350, {alice: {d: s - 0.01 for d, s in own.items()}, "baseline": base})
    copier = at(w.chain, 1360)                           # val3 commits val2's hash and republishes val2's report
    copier.hotkey = "val3"
    copier.commit(copier.data["commitments"]["val2"]["data"])
    w.store.publish(1, "val3", w.store.fetch(1, "val2"))
    run(w, 1500)
    assert w.state.exam["settled_with"] == ["val2"]


def test_a_report_published_late_settles_the_round_again(world):
    w = world
    two_validators(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1)
    run(w, 1300)
    alice = package_of(w, "alice")
    own = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / f"{alice}.json").read_text())
    base = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / "baseline.json").read_text())
    second_validator(w, exam, 1350, {alice: {d: s - 0.01 for d, s in own.items()}, "baseline": base})
    late = w.store.fetch(1, "val2")
    (w.store.root / "1" / "val2.json").unlink()          # its hash is on chain in time; the file is not there yet
    run(w, 1500)
    assert w.state.exam["settled_with"] == [] and results_of(w, 1)[alice] == pytest.approx(own)
    w.store.publish(1, "val2", late)
    run(w, 1510)
    assert w.state.exam["settled_with"] == ["val2"]
    assert results_of(w, 1)[alice] == pytest.approx({d: s - 0.01 for d, s in own.items()})


def test_a_round_that_was_evaluated_is_settled_when_the_validator_comes_back(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    assert run(w, 1300) == {}                            # evaluated and reported; then the validator is down
    exam_for(w, 2)
    assert run(w, 2500) == {1: 1.0}                      # back in round 2: round 1 is published and settled first
    assert w.store.fetch(1, "validator") and "baseline" in results_of(w, 1)
    assert verdict(w, "alice")["documents"] == 40        # and its scores are evidence in round 2


def test_an_exam_that_changes_after_it_was_settled_is_settled_again(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    assert run(w, 1500) == {1: 1.0}
    index = json.loads((w.exams / "1" / "exam.json").read_text(encoding="utf-8"))
    index["qualifier"] = index["qualifier"][:2]          # the owner republishes the exam
    (w.exams / "1" / "exam.json").write_text(json.dumps(index), encoding="utf-8")
    first = w.state.exam["reported"]
    assert run(w, 1510) == {1: 1.0}
    assert w.state.exam["reported"] != first and w.state.settled_round == 1 and "baseline" in results_of(w, 1)


def test_a_new_validator_takes_the_age_of_a_record_from_the_others(world):
    w = world
    two_validators(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 3)                                # this validator's first round is round 3
    run(w, 3300)
    alice = package_of(w, "alice")
    own = json.loads((w.tmp / "state" / "rounds" / "3" / "own" / f"{alice}.json").read_text())
    base = json.loads((w.tmp / "state" / "rounds" / "3" / "own" / "baseline.json").read_text())
    body = reports.build(round_index=3, exam_digest=exam.digest, contract_version=V2.version, hotkey="val2",
                         scores={alice: own, "baseline": base}, outcomes={}, entries={},
                         ledger={f"alice|{alice}": 1}, strikes={}, cooldowns={})
    data = reports.encode(body)
    chain = at(w.chain, 3350)
    chain.hotkey = "val2"
    chain.commit(reports.commitment(3, reports.digest(data)))
    w.store.publish(3, "val2", data)
    assert run(w, 3500) == {1: 1.0}
    assert w.state.ledger == {f"alice|{alice}": 1}       # a record since round 1, as val2 has known it


def test_the_audit_sample_cannot_be_predicted_by_others(world):
    w = world
    exam = exam_for(w, 1)
    other = validator.State(w.tmp / "other" / "state.json")
    assert w.state.secret != other.secret and len(w.state.secret) == 32
    samples = [exams.pick(exam.documents, exam.part, 4, f"audit:{secret}:1") for secret in (w.state.secret, other.secret)]
    assert samples[0] != samples[1]
    w.state.save()
    assert validator.State(w.state.path).secret == w.state.secret   # and it survives a restart


def test_a_departed_record_still_raises_the_bar(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 200)   # weaker, committed in alice's time
    answers = engine(by_fill({1: 0, 2: 2}))
    exam_for(w, 1)
    assert run(w, 1500, answers) == {1: 1.0}
    chain = FakeChain(w.chain)
    chain.data["neurons"] = [n for n in chain.data["neurons"] if n["hotkey"] != "alice"]   # alice leaves the subnet
    chain.save()
    exam_for(w, 2)
    assert run(w, 2500, answers) == {}     # her record is paid to no one, and bob is still behind it
    assert len(w.state.ghosts) == 1 and not verdict(w, "bob")["record"]
    assert verdict(w, "bob")["front"] == package_of(w, "alice")


def test_a_validator_with_little_stake_cannot_make_a_new_record_old(world):
    w = world
    two_validators(w)                                    # this validator holds 100, val2 1000
    chain = FakeChain(w.chain)
    chain.add_neuron(Neuron(13, "val3", 1.0, True, 1))
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 3)
    run(w, 3300)
    alice = package_of(w, "alice")
    body = reports.build(round_index=3, exam_digest=exam.digest, contract_version=V2.version, hotkey="val3",
                         scores={}, outcomes={}, entries={}, ledger={f"alice|{alice}": 0}, strikes={}, cooldowns={})
    data = reports.encode(body)
    chain = at(w.chain, 3350)
    chain.hotkey = "val3"
    chain.commit(reports.commitment(3, reports.digest(data)))
    w.store.publish(3, "val3", data)
    assert run(w, 3500) == {1: 1.0}
    assert w.state.exam["settled_with"] == ["val3"] and w.state.ledger == {f"alice|{alice}": 3}


def test_a_package_tried_again_is_not_stopped_by_one_ranked_after_it(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/better", make_adapter(w.tmp / "b", fill=2), 200)
    exam, failures = exam_for(w, 1), []
    answers = engine(by_fill({1: 3, 2: 0}))

    def answer(adapter_dir, request):                    # alice's first evaluation fails; bob's runs before her second
        if adapter_dir is not None and fill_of(adapter_dir) == 1 and not failures:
            failures.append(True)
            raise RuntimeError("CUDA out of memory")
        return answers.answer(adapter_dir, request)
    run(w, 1100, EchoEngine(answer))
    run(w, 1110, EchoEngine(answer))
    assert w.state.exam["outcomes"][package_of(w, "alice")]["full"]      # far behind bob, but bob is not her bar
    assert set(run(w, 1500, EchoEngine(answer))) == {1, 2}
    assert verdict(w, "alice")["documents"] == verdict(w, "bob")["documents"] == len(exam.documents)


def test_a_round_from_a_release_that_did_not_count_attempts_is_picked_up(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)

    class NoExams:
        def load(self, round_index, contract):
            raise exams.ExamNotReady("not here yet")
    validator.round_step(at(w.chain, 1100), w.hub, engine(), V2, 1, NoExams(), w.store, w.state)   # the round opens
    del w.state.exam["attempts"]                         # as the release before wrote it
    assert run(w, 1500) == {1: 1.0}


def test_a_round_that_cannot_be_settled_any_more_does_not_stop_the_next(world, monkeypatch):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    assert run(w, 1300) == {}                            # evaluated and reported; then the validator is down
    exam_for(w, 2)

    def gone(chain, source, store, state, contract, files):
        raise RuntimeError("State already discarded for that block")
    monkeypatch.setattr(validator, "finish_previous", gone)
    for block in range(2100, 2100 + 10 * (validator.FINISH_ATTEMPTS - 1), 10):
        with pytest.raises(RuntimeError):                # a failure that may pass is tried again first
            run(w, block)
    assert w.state.exam["round"] == 1
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 2200)
    assert run(w, 2500) == {1: 1.0}                      # then round 2 opens, is evaluated and settled without round 1
    assert w.state.exam["round"] == 2 and w.state.settled_round == 2
    assert any(key.startswith("bob|") for key in w.state.read_at)   # and reading goes on in that pass


def test_the_weights_in_force_are_sent_when_settling_fails(world, monkeypatch):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    assert run(w, 1500) == {1: 1.0}
    at(w.chain, 1510, weights={})

    def broken(*args):
        raise RuntimeError("State already discarded for that block")
    monkeypatch.setattr(validator, "settle", broken)
    with pytest.raises(RuntimeError):
        run(w, 1510, chain=FakeChain(w.chain))
    assert FakeChain(w.chain).data["weights"] == {"1": 1.0}


def test_settling_again_needs_the_chains_past_only_once(world):
    w = world
    two_validators(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1)
    run(w, 1300)
    alice = package_of(w, "alice")
    own = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / f"{alice}.json").read_text())
    base = json.loads((w.tmp / "state" / "rounds" / "1" / "own" / "baseline.json").read_text())
    second_validator(w, exam, 1350, {alice: {d: s - 0.01 for d, s in own.items()}, "baseline": base})
    late = w.store.fetch(1, "val2")
    (w.store.root / "1" / "val2.json").unlink()
    run(w, 1500)                                         # settled with what was committed by the report time
    assert w.state.exam["committed"]["reports"].keys() == {"val2"} and w.state.exam["settled_with"] == []

    class Pruned(FakeChain):                             # a node that no longer holds the state of old blocks
        def commitments_at(self, block):
            raise RuntimeError("state discarded")

        def neurons_at(self, block):
            raise RuntimeError("state discarded")
    chain = Pruned(w.chain)
    chain.data["block"] = 1900
    chain.save()
    assert run(w, 1900, chain=chain) == {1: 1.0}         # no report turned up: nothing to do, and nothing fails
    w.store.publish(1, "val2", late)
    assert run(w, 1910, chain=Pruned(w.chain)) == {1: 1.0}
    assert w.state.exam["settled_with"] == ["val2"]      # the late report is used without reading the past again


def three_rounds(w, answers) -> None:
    """Rounds 1 to 3, each evaluated and settled in one pass: every package held from the start then had the
    evidence_rounds (3) evaluations of the test contract."""
    for r in (1, 2, 3):
        exam_for(w, r)
        run(w, 1000 * r + 500, answers)


def pressed(w, answers, calls: list):
    """A pass of round 4 from block 4010 in which every document takes six blocks, 120 a package: after the
    base model there is time for two packages before the report time at block 4400."""
    exam_for(w, 4)
    chain = at(w.chain, 4010)

    def answer(adapter_dir, request):
        chain.data["block"] += 6
        calls.append(None if adapter_dir is None else fill_of(adapter_dir))
        return answers.answer(adapter_dir, request)
    run(w, 4010, EchoEngine(answer), chain=chain)
    return chain


def test_when_a_round_does_not_fit_a_new_package_comes_before_one_that_had_its_rounds(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/equal", make_adapter(w.tmp / "b", fill=2), 200)
    answers = engine(by_fill({1: 1, 2: 1, 3: 0}))        # bob adds nothing to alice's record; carol will
    three_rounds(w, answers)
    assert w.state.runs[package_of(w, "bob")] == 3 and not verdict(w, "bob")["record"]
    submit(w, "carol", "carol/better", make_adapter(w.tmp / "c", fill=3), 3600)
    run(w, 3990, answers)                                # read before round 4 opens
    calls = []
    chain = pressed(w, answers, calls)
    assert set(calls) == {None, 1, 3}                    # the record, then the new package; bob is the one left out
    assert chain.data["commitments"]["validator"]["block"] == 4370       # and the report is on chain in time
    assert package_of(w, "bob") not in w.state.exam["outcomes"]
    assert set(run(w, 4500, answers)) == {1, 3}          # so the improvement is found, and paid


def test_an_unproven_front_is_evaluated_before_newer_packages_when_time_is_short(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/ahead", make_adapter(w.tmp / "b", fill=2), 200)

    def wrong(fill, document):   # bob is ahead of alice on one invoice a round: a front, but never proven
        return 0 if fill == 2 and document.endswith("de-invoice-two-vat-rates-0") else 1
    answers = engine(wrong)
    three_rounds(w, answers)
    assert verdict(w, "bob")["delta"] > 0 and not verdict(w, "bob")["record"]
    submit(w, "dave", "dave/new", make_adapter(w.tmp / "d", fill=4), 3600)
    run(w, 3990, answers)
    calls = []
    pressed(w, answers, calls)
    # bob had his three rounds, but what dave would be measured against is not left out for dave
    assert set(calls) == {None, 1, 2} and w.state.exam["fronts"] == sorted(
        f"{hotkey}|{package_of(w, hotkey)}" for hotkey in ("alice", "bob"))


def test_evaluations_thrown_away_with_a_changed_exam_are_not_counted(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1)
    run(w, 1100)
    assert w.state.runs == {package_of(w, "alice"): 1}
    index = json.loads((w.exams / "1" / "exam.json").read_text(encoding="utf-8"))
    index["qualifier"] = index["qualifier"][:2]          # the owner republishes the exam
    (w.exams / "1" / "exam.json").write_text(json.dumps(index), encoding="utf-8")
    run(w, 1200)
    assert w.state.runs == {package_of(w, "alice"): 1}   # evaluated again, and still one round


def test_a_validator_that_evaluates_late_goes_on_reading(world):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    better = make_adapter(w.tmp / "b", fill=2)
    revision = w.hub.upload(better, "bob/adapter")
    bobs = Submission.of("bob/adapter", revision, sha256_file(better / "adapter_model.safetensors"), "bob").encode()
    for r in (1, 2):
        exam_for(w, r)
    answers, calls = engine(by_fill({1: 3, 2: 0})), []
    chain = at(w.chain, 1450)                            # it starts after round 1's report time

    def answer(adapter_dir, request):                    # and while it evaluates, time passes and bob commits
        if adapter_dir is not None and "bob" not in chain.data["commitments"]:
            chain.data["commitments"]["bob"] = {"data": bobs, "block": 1700}
            chain.data["block"] = 1800
        return answers.answer(adapter_dir, request)
    assert run(w, 1450, EchoEngine(answer), chain=chain) == {1: 1.0}
    assert any(key.startswith("bob|") for key in w.state.read_at)        # copied before round 2 opens, not after
    late = engine(by_fill({1: 3, 2: 0}), calls)
    assert set(run(w, 2500, late)) == {1, 2}             # so bob takes part in round 2
    assert {document.split("-")[0] for fill, document in calls if fill == 2} == {"r2"}


def test_an_exact_copy_does_not_stand_before_the_owner_of_the_weights(world):
    w = world
    hub, package = Flaky(w.hub.root), make_adapter(w.tmp / "a", fill=1)
    hub.hidden = {"alice/adapter"}                       # alice's publish failed at first
    submit(w, "alice", "alice/adapter", package, 100)
    run(w, 150, hub=hub)                                 # not readable: she will rank from the block she is read
    hub.hidden = set()
    submit(w, "carol", "carol/copy", package, 160)       # the same files, committed before validators read alice
    run(w, 200, hub=hub)
    alice = next(k for k in w.state.resolved if k.startswith("alice|"))
    carol = next(k for k in w.state.resolved if k.startswith("carol|"))
    assert w.state.first_block("carol", carol) == 160 < w.state.first_block("alice", alice) == 200
    exam_for(w, 1)
    # The copy is alice's package, and never paid. It must not make her beat her own package either.
    assert run(w, 1500, hub=hub) == {1: 1.0}
    assert verdict(w, "alice")["record"] and not any(mark.startswith("carol|") for mark in w.state.exam["verdicts"])


# --- the exam anchor: the owner names each round's exam on chain ----------------------------------------------

ANCHORED = dataclasses.replace(V2, exam_anchor="owner")


def with_owner(w) -> None:
    chain = FakeChain(w.chain)
    chain.add_neuron(Neuron(OWNER_UID, "owner", 0.0, False, 1))


def commit_exam(w, round_index, block, contract=ANCHORED, expect=0):
    contract_file = w.tmp / "contract-anchored.json"
    contract_file.write_text(json.dumps(dataclasses.asdict(contract)), encoding="utf-8")
    at(w.chain, block)
    commit = load_script("commit_exam")
    args = ["--exam", str(w.exams / str(round_index)), "--contract", str(contract_file), "--fake-chain", str(w.chain),
            "--wallet.hotkey", "owner"]
    if expect == 0:
        assert commit.main(args) == 0
    else:
        with pytest.raises(SystemExit, match=expect):
            commit.main(args)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_the_exam_the_owner_committed_is_evaluated(world, caplog):
    w = world
    with_owner(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1, ANCHORED)
    commit_exam(w, 1, 900)
    assert FakeChain(w.chain).data["commitments"]["owner"]["data"] == exams.commitment(1, exam.digest)
    assert run(w, 1500, contract=ANCHORED) == {1: 1.0}
    assert w.state.exam["anchor"] == exam.digest


def test_a_swapped_exam_is_not_evaluated(world, caplog):
    w = world
    with_owner(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1, ANCHORED)
    commit_exam(w, 1, 900)
    index = json.loads((w.exams / "1" / "exam.json").read_text(encoding="utf-8"))
    index["qualifier"] = index["qualifier"][:2]           # someone on the way changes the exam
    (w.exams / "1" / "exam.json").write_text(json.dumps(index), encoding="utf-8")
    calls = []
    with caplog.at_level("ERROR", logger="pecunia.validator"):
        assert run(w, 1500, engine(calls=calls), contract=ANCHORED) == {}
    assert "is not the one the owner committed" in caplog.text and calls == [] and not w.state.exam["reported"]


def test_an_exam_the_owner_did_not_commit_by_the_deadline_is_not_evaluated(world, caplog):
    w = world
    with_owner(w)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam_for(w, 1, ANCHORED)
    chain = at(w.chain, 990)                              # after the deadline at 950: too late, and refused
    commit_exam(w, 1, 990, expect="submissions closed")
    chain = FakeChain(w.chain, hotkey="owner")            # committed by hand all the same
    chain.commit(exams.commitment(1, exams.load(w.exams / "1", 1, ANCHORED).digest))
    with caplog.at_level("ERROR", logger="pecunia.validator"):
        assert run(w, 1500, contract=ANCHORED) == {}
    assert "committed no exam for this round by the deadline" in caplog.text


def test_only_the_owners_hotkey_can_name_the_exam(world):
    w = world
    with_owner(w)
    exam = exam_for(w, 1, ANCHORED)
    chain = at(w.chain, 900)
    chain.hotkey = "bob"                                  # anyone can commit text, but it is not the owner's
    chain.commit(exams.commitment(1, exam.digest))
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    assert run(w, 1500, contract=ANCHORED) == {}
    contract_file = w.tmp / "c.json"
    contract_file.write_text(json.dumps(dataclasses.asdict(ANCHORED)), encoding="utf-8")
    with pytest.raises(SystemExit, match="not the subnet owner's hotkey"):
        load_script("commit_exam").main(["--exam", str(w.exams / "1"), "--contract", str(contract_file),
                                         "--fake-chain", str(w.chain), "--wallet.hotkey", "bob"])


def test_the_exam_commitment_and_the_owners_report_hash_share_one_hotkey(world):
    w = world
    with_owner(w)
    owner = FakeChain(w.chain, hotkey="owner")
    owner.data["block"] = 1350
    owner.commit(reports.commitment(1, "a" * 64))          # the owner's validator reported round 1 at 1350
    exam_for(w, 2, ANCHORED)
    commit_exam(w, 2, 1390, expect="must stand until")    # before round 1's report time (1400): refused
    commit_exam(w, 2, 1450)                               # after it: the exam for round 2 is committed

    class Late:                                           # the owner's validator writes round 1's report only now
        round, digest = 1, "e" * 64
    chain = at(w.chain, 1460)
    chain.hotkey = "owner"
    assert validator.erases_exam(chain, ANCHORED, Late) == 2   # committing it would erase round 2's anchor
    chain.data["block"] = 2000                                 # after round 2's deadline it no longer would
    assert validator.erases_exam(chain, ANCHORED, Late) is None


def test_a_cooling_hotkey_is_not_paid_through_another_hotkeys_copy(world):
    w = world
    strict = dataclasses.replace(V2, strikes_for_cooldown=1, cooldown_rounds=1)
    submit(w, "alice", "alice/ramble", make_adapter(w.tmp / "r", fill=5), 100)
    exam_for(w, 1, strict)
    run(w, 1500, engine(cut=lambda fill, document: fill == 5), contract=strict)
    assert w.state.cooldowns == {"alice": 3}            # alice sits round 2 out

    good = make_adapter(w.tmp / "good", fill=4)
    submit(w, "alice", "alice/good", good, 1600)        # alice commits first: she owns the weights
    submit(w, "carol", "carol/copy", good, 1610)        # a second hotkey commits the very same package
    run(w, 1990, engine(), contract=strict)
    exam_for(w, 2, strict)
    paid = run(w, 2500, engine(), contract=strict)
    assert package_of(w, "alice") == package_of(w, "carol")
    assert 1 not in paid                                # the cooldown holds: alice is neither ranked nor paid


class _HubDownFor(LocalHub):
    down: set = set()

    def resolve(self, submission, hotkey, max_bytes):
        if submission.repo in self.down:
            raise FetchError("model info: Hugging Face answered HTTP 503", transient=True)
        return super().resolve(submission, hotkey, max_bytes)


def test_a_named_baseline_runs_from_its_kept_copy_when_its_repo_is_unreachable(world):
    w = world
    reference = make_adapter(w.tmp / "reference", fill=9)
    revision = w.hub.upload(reference, "owner/baseline")
    named = dataclasses.replace(V2, baseline={"repo": "owner/baseline", "revision": revision,
                                              "sha256": sha256_file(reference / "adapter_model.safetensors")})
    submit(w, "bob", "bob/better", make_adapter(w.tmp / "b", fill=2), 200)
    hub = _HubDownFor(w.hub.root)
    exam_for(w, 1, named)
    answers = engine(by_fill({9: 2, 2: 0}))
    assert run(w, 1500, answers, contract=named, hub=hub) == {2: 1.0}
    hub.down = {"owner/baseline"}                       # only the reference's repo is unreachable from here on
    exam_for(w, 2, named)
    for block in (2100, 2300, 2450, 2600):
        run(w, block, answers, contract=named, hub=hub)
    assert w.state.exam["reported"]                     # the round is reported all the same


class _SlowFor(LocalHub):
    slow: set = set()

    def download(self, submission, package, dest):
        if submission.repo in self.slow:
            raise FetchError("download of adapter_model.safetensors: ReadTimeout: timed out", transient=True)
        return super().download(submission, package, dest)


def test_a_download_that_keeps_failing_does_not_hold_the_report_back(world):
    w = world
    quick = dataclasses.replace(V2, max_retry_blocks=50)
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    submit(w, "bob", "bob/adapter", make_adapter(w.tmp / "b", fill=2), 110)
    hub = _SlowFor(w.hub.root)
    exam_for(w, 1, quick)
    run(w, 900, contract=quick, hub=hub)                                  # both read and copied in time
    shutil.rmtree(w.tmp / "state" / "packages" / package_of(w, "bob"))    # this machine loses one copy
    hub.slow = {"bob/adapter"}                                            # and bob's repo keeps timing out
    for block in range(1010, 1400, 40):
        run(w, block, contract=quick, hub=hub)
    assert w.state.exam["reported"]                     # bob scores nothing this round once max_retry_blocks passed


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


def test_the_status_ends_an_evaluation_that_raises(world, monkeypatch):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1)
    now = Watched()
    monkeypatch.setattr(validator, "NOW", now)
    real = validator.examine_package

    def lost(engine, folder, *rest):
        if folder is not None and fill_of(folder) == 1:
            raise FetchError("the kept copy vanished", local=True)
        return real(engine, folder, *rest)
    monkeypatch.setattr(validator, "examine_package", lost)
    run(w, 1500)
    assert ("exam", "alice", len(exam.documents)) in now.seen
    assert now.job is None and now.last["miner"] == "alice" and now.last["ok"] is False


def test_the_status_follows_the_round(world, monkeypatch):
    w = world
    submit(w, "alice", "alice/adapter", make_adapter(w.tmp / "a", fill=1), 100)
    exam = exam_for(w, 1)
    now = Watched()
    monkeypatch.setattr(validator, "NOW", now)
    assert run(w, 1500) == {1: 1.0}
    documents = len(exam.documents)
    assert now.seen[:2] == [("baseline", None, documents), ("exam", "alice", documents)]
    assert now.seen.index("reporting") < now.seen.index("setting_weights")
    assert now.state == "idle" and now.round == 1
    assert now.last == {"round": 1, "kind": "exam", "miner": "alice", "score_micro": None, "full": True,
                        "ok": True, "finished_at": now.last["finished_at"]}   # the report publishes the score
    assert run(w, 2500) == {1: 1.0}   # round 2 has no exam on this machine
    assert now.state == "waiting_for_exam"


def test_a_copy_of_an_earlier_package_never_takes_part(world):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    w = world
    original = random_lora(1)
    submit(w, "alice", "alice/adapter", lora_package(w.tmp / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}  # the same adapter, three times as strong
    submit(w, "bob", "bob/copy", lora_package(w.tmp / "b", stronger, fill=2), 110)
    exam_for(w, 1)
    calls, gate = [], duplicates.Gate(w.tmp / "sketches", V2, w.state.secret)
    assert run(w, 1500, engine(by_fill({1: 0, 2: 0}), calls), gate=gate) == {1: 1.0}
    assert {fill for fill, _ in calls} == {None, 1}   # the copy never ran
    key = next(k for k in w.state.resolved if k.startswith("bob|"))
    assert w.state.failures[key] == "a copy of a package alice committed earlier"
    assert {p.name for p in (w.tmp / "state" / "packages").iterdir()} == {package_of(w, "alice")}  # nor is it kept
    exam_for(w, 2)
    run(w, 2500, engine(by_fill({1: 0, 2: 0}), calls), gate=gate)
    assert {fill for fill, _ in calls} == {None, 1}   # nor does it run in the next round


def test_packages_read_before_the_copy_check_are_checked_from_the_kept_copies(world):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    w = world
    original = random_lora(2)
    submit(w, "alice", "alice/adapter", lora_package(w.tmp / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}
    submit(w, "bob", "bob/copy", lora_package(w.tmp / "b", stronger, fill=2), 110)
    run(w, 900)                                       # read and kept without the check
    assert w.state.prints == {} and len(w.state.read_at) == 2
    exam_for(w, 1)
    calls = []
    gate = duplicates.Gate(w.tmp / "sketches", V2, w.state.secret)
    assert run(w, 1500, engine(by_fill({1: 0, 2: 0}), calls), gate=gate) == {1: 1.0}
    assert {fill for fill, _ in calls} == {None, 1}
    assert package_of(w, "bob") in w.state.copies and package_of(w, "alice") in w.state.prints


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


def test_a_copy_check_that_fails_is_tried_again_once_a_pass(world, monkeypatch):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    w = world
    original = random_lora(3)
    submit(w, "alice", "alice/adapter", lora_package(w.tmp / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}
    submit(w, "bob", "bob/copy", lora_package(w.tmp / "b", stronger, fill=2), 110)
    gate = duplicates.Gate(w.tmp / "sketches", V2, w.state.secret)
    failed = failing_sketches(monkeypatch, duplicates, 2)
    run(w, 900, gate=gate)
    assert len(failed) == 1 and len(w.state.read_at) == 2      # read unchecked, and not tried again in the same pass
    run(w, 950, gate=gate)
    assert len(failed) == 2 and package_of(w, "bob") not in w.state.prints
    monkeypatch.undo()
    exam_for(w, 1)
    calls = []
    assert run(w, 1500, engine(by_fill({1: 0, 2: 0}), calls), gate=gate) == {1: 1.0}
    assert {fill for fill, _ in calls} == {None, 1}           # the third try finds the copy before it runs
    assert package_of(w, "bob") in w.state.copies


def test_a_package_whose_copy_check_keeps_failing_goes_on_unchecked(world, monkeypatch):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    w = world
    original = random_lora(4)
    submit(w, "alice", "alice/adapter", lora_package(w.tmp / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}
    submit(w, "bob", "bob/copy", lora_package(w.tmp / "b", stronger, fill=2), 110)
    gate = duplicates.Gate(w.tmp / "sketches", V2, w.state.secret)
    failed = failing_sketches(monkeypatch, duplicates, 2)
    for block in (900, 950, 1000, 1050):
        run(w, block, gate=gate)
    assert len(failed) == validator.CHECK_ATTEMPTS == 3              # not tried after the third failure
    assert package_of(w, "bob") in w.state.prints and w.state.copies == {}
