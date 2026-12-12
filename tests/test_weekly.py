"""The weekly contract: a competition every week, from the contract's first week on. Its clock, its opening, the
week's documents, the rules that settle a week, the receipts submissions are read from, and the validator and the
miner that follow it."""
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pecunia import benchmark, chain as chains, contract as contracts, status, weekly
from pecunia.adapter import sha256_file
from pecunia.chain import BittensorChain, FakeChain, Neuron, PaidCommitment
from pecunia.commitment import Submission
from pecunia.hub import FetchError, LocalHub
from pecunia.inference import AdapterRejected, EchoEngine
from tests.helpers import EXAMPLES, make_adapter

ROOT = Path(__file__).resolve().parents[1]
WEEKLY = contracts.load()
PUBLIC = {name: value for name, value in dataclasses.asdict(WEEKLY).items() if name not in contracts.EXAM_FIELDS}
EXAM = {"contract": WEEKLY.version, "exam_country": "ZZ", "exam_tiers": [1, 2], "documents_per_tier": 2,
        "exam_captures": [0, 0]}         # a test exam: the subnet's own is in the owner's exam file, not in this repo
SMALL = dataclasses.replace(WEEKLY, exam_documents=4, first_week=2971,   # 4 exam and 4 confirmation documents, open
                            **{name: EXAM[name] for name in contracts.EXAM_FIELDS})   # from block 0 of the fake chain
CAPTURED = dataclasses.replace(SMALL, exam_captures=[1, 2])   # tier 1: a scan or photo and an original; tier 2: two
FIRST = 1797292800                                       # Tuesday 2026-12-15 00:00 UTC: week 2971 begins
WEEK_BLOCKS, DAY_BLOCKS = 604800 // 12, 86400 // 12      # on the fake chain, block 0 is FIRST and blocks are 12 s
FEE = WEEKLY.submission_fee
FIELDS = ("grand_total", "invoice_date", "invoice_number", "currency")  # blanked in this order to make answers worse


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "neurons" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


miner, validator = load("miner"), load("validator")


def make_week_pool(root: Path, tiers=(1, 2), per_tier: int = 4, captured: int = 0) -> Path:
    """Originals of a test country, ZZ, per_tier of each tier, made from the schema examples with a page and its OCR
    each; a scan of one of them; `captured` invoices of each tier that are in the pool only as a scan or a photo, in
    turn; and documents no week may draw: one of another country, an altered copy that is no scan or photo, one
    without a tier. Returns the manifest."""
    for sub in ("pages", "annotations", "manifests", "ocr"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    examples, lines = sorted(EXAMPLES.glob("*.json")), []

    def add(doc_id: str, example: Path, **changes) -> None:
        (root / "annotations" / f"{doc_id}.json").write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        Image.new("RGB", (64, 96), "white").save(root / "pages" / f"{doc_id}_p1.png")
        (root / "ocr" / f"{doc_id}_p1.json").write_text(json.dumps(
            {"engine": "test", "width": 64, "height": 96, "blocks": [{"label": "text", "bbox": [0, 0, 1, 1],
                                                                      "text": doc_id}]}), encoding="utf-8")
        gt = json.loads(example.read_text(encoding="utf-8"))
        lines.append(json.dumps({
            "document_id": doc_id, "dataset_version": "test", "schema_version": "invoice-v1", "split": "hidden",
            "source": "test", "source_record_id": None, "license": "test", "origin": "synthetic",
            "parent_document_id": None, "augmentation": [], "language": "en", "country": "ZZ",
            "document_type": gt["document_type"], "page_count": 1, "is_multi_page": False, "has_line_items": True,
            "has_tax": True, "difficulty": "tier01", "supplier_key": None, "template_key": None,
            "original_path": f"pages/{doc_id}_p1.png", "original_sha256": "0" * 64,
            "page_paths": [f"pages/{doc_id}_p1.png"], "ocr_paths": [f"ocr/{doc_id}_p1.json"],
            "annotation_path": f"annotations/{doc_id}.json",
            "annotation_levels": ["document", "field", "line_item", "financial"], "known_exceptions": [], **changes}))

    for n, (tier, i) in enumerate((tier, i) for tier in tiers for i in range(per_tier)):
        add(f"zz-t{tier:02d}-{i}", examples[n % len(examples)], difficulty=f"tier{tier:02d}")
    for n, (tier, i) in enumerate((tier, i) for tier in tiers for i in range(captured)):
        kind = ("scan:300dpi", "photo:handheld")[i % 2]
        add(f"zz-t{tier:02d}-c{i}-{kind[:4]}", examples[n % len(examples)], difficulty=f"tier{tier:02d}",
            origin="augmented", parent_document_id=f"zz-t{tier:02d}-c{i}", augmentation=["print", kind, "jpeg:85"])
    add("de-t01-0", examples[0], country="DE")
    add("zz-t01-0-scan", examples[0], parent_document_id="zz-t01-0", augmentation=["scan:300dpi"])
    add("zz-t01-1-copy", examples[0], parent_document_id="zz-t01-1", augmentation=["rotate:3", "jpeg:40"])
    add("zz-easy-0", examples[0], difficulty="easy")
    manifest = root / "manifests" / "pool.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


@pytest.fixture
def world(tmp_path):
    chain = FakeChain(tmp_path / "chain.json")
    chain.data.update(genesis=FIRST, block_seconds=12, prices={"1": FEE})
    for uid, hotkey in enumerate(["alice", "bob", "carol", "dave"], 1):
        chain.add_neuron(Neuron(uid, hotkey, 0.0, False, 1))
    manifest = make_week_pool(tmp_path / "pool")
    return SimpleNamespace(tmp=tmp_path, chain=chain.path, hub=LocalHub(tmp_path / "hub"), manifest=manifest,
                           pool=benchmark.load_pool([manifest]))


@pytest.fixture
def now(monkeypatch):
    found = status.Status()
    monkeypatch.setattr(validator, "NOW", found)
    return found


@pytest.fixture
def shown(now, monkeypatch):
    """Every result the heartbeat shows, in order, as the validator's status holds it."""
    seen = []
    for name in ("end", "refused"):
        def record(*args, _method=getattr(now, name), **kwargs):
            before = now.last
            _method(*args, **kwargs)
            if now.last is not before:
                seen.append(dict(now.last))
        monkeypatch.setattr(now, name, record)
    return seen


def ends(shown: list) -> set:
    """How each pack's results ended: (hotkey, block, "failed", "copy", ... or the kind of result)."""
    return {(r["miner"], r["committed_block"], r.get("refused") or r["kind"]) for r in shown if r["miner"]}


def at(w, block: int) -> FakeChain:
    chain = FakeChain(w.chain)
    chain.data["block"] = block
    chain.save()
    return chain


def pay(w, hotkey: str, repo: str, adapter: Path, block: int, hub=None) -> None:
    """`hotkey` uploads the adapter to a new repo and, at `block`, pays for a commitment that names it."""
    chain = at(w, block)
    revision = (hub or w.hub).upload(adapter, repo)
    data = Submission.of(repo, revision, sha256_file(adapter / "adapter_model.safetensors"), hotkey).encode()
    chain.commit_paid(data, 1, FEE, hotkey=hotkey)


def fill_of(folder) -> int:
    return (Path(folder) / "adapter_model.safetensors").read_bytes()[-1]


def engine(pool: list, wrong=lambda folder: 0, calls: list | None = None, rejects=lambda folder, document: False
           ) -> EchoEngine:
    """Ground-truth answers with wrong(folder) fields blanked (None: no answer at all); the base model finds
    nothing. `calls` collects (fill byte or None for the base model, document id) for every answer. An adapter the
    engine cannot load on a document, by rejects(folder, document id), is rejected there."""
    answers = {d.id: json.loads(json.dumps(d.gt, default=float)) for d in pool}

    def answer(folder, request):
        if calls is not None:
            calls.append((None if folder is None else fill_of(folder), request.document_id))
        if folder is not None and rejects(folder, request.document_id):
            raise AdapterRejected("the engine could not load it")
        blanked = None if folder is None else wrong(folder)
        if blanked is None:
            return "{}"
        gt = dict(answers[request.document_id])
        for field in FIELDS[:blanked]:
            gt[field] = None
        return json.dumps(gt)
    return EchoEngine(answer)


def by_fill(blanked: dict):
    return lambda folder: blanked[fill_of(folder)]


def contract_file(root: Path, **changes) -> str:
    """The shipped contract with `changes`, written to a file for the command line."""
    path = root / f"contract-{len(list(root.glob('contract-*.json')))}.json"
    path.write_text(json.dumps({**PUBLIC, **changes}), encoding="utf-8")
    return str(path)


def step(w, block: int, eng, state, contract=SMALL, hub=None, gate=None):
    return validator.week_step(at(w, block), hub or w.hub, eng, contract, 1, w.pool, state, w.tmp / "work",
                               gate=gate)


def packs(state, week: int = 2971) -> dict:
    return state.weeks[str(week)]["packs"]


def bittensor_chain(client, netuid: int = 7) -> BittensorChain:
    """A BittensorChain whose every connection is `client`."""
    class Subtensor:
        def __init__(self, network):
            pass

        async def __aenter__(self):
            return client

        async def __aexit__(self, *exc):
            return False

    chain = object.__new__(BittensorChain)
    chain.bt, chain.network, chain.netuid, chain.hotkey = SimpleNamespace(Subtensor=Subtensor), "test", netuid, "me"
    return chain


class Flaky(LocalHub):
    """A hub that answers like an outage for the repos in `down` and like a private repo for those in `hidden`."""

    def __init__(self, root):
        super().__init__(root)
        self.down, self.hidden = set(), set()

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
        return super().download(submission, package, dest)


# --- the clock, the contract and the week's documents -------------------------------------------------------------

def test_weeks_start_on_tuesday_at_midnight_utc():
    assert datetime.fromtimestamp(FIRST, timezone.utc).strftime("%A %H:%M") == "Tuesday 00:00"
    assert weekly.week_of(WEEKLY, FIRST) == 2971 and weekly.week_of(WEEKLY, FIRST - 1) == 2970
    assert weekly.week_start(WEEKLY, 2971) == FIRST
    assert weekly.week_of(WEEKLY, FIRST + 7 * 86400 - 1) == 2971 and weekly.week_of(WEEKLY, FIRST + 7 * 86400) == 2972
    assert weekly.settle_time(WEEKLY, 2971) == FIRST + 7 * 86400 + 12 * 3600       # Tuesday 2026-12-22 12:00 UTC
    assert weekly.day_of(FIRST) == weekly.day_of(FIRST + 86399) == weekly.day_of(FIRST + 86400) - 1


def test_the_shipped_contract_is_the_weekly_one():
    assert isinstance(WEEKLY, contracts.WeeklyContract) and WEEKLY.version == contracts.WEEKLY_VERSION == "contract-v1.3"
    assert WEEKLY.first_week is None                                # closed: the owner opens it with a first week
    assert (WEEKLY.network, WEEKLY.netuid) == ("test", 661)         # the testnet subnet, so --netuid alone stays there
    assert (WEEKLY.submission_channel, WEEKLY.submission_fee, WEEKLY.submissions_per_day) == (1, 150_000_000, 3)
    assert (WEEKLY.pay, WEEKLY.margin) == ("gain", 0.015)
    exam = WEEKLY.exam_documents
    assert exam == 40                                               # and as many to confirm on
    assert exam * WEEKLY.max_seconds_per_document <= WEEKLY.max_seconds_per_evaluation   # 1,200 s of 1,800
    assert all(getattr(WEEKLY, name) is None for name in contracts.EXAM_FIELDS)   # what they are: the owner's exam file
    earlier = contracts.load(contracts.V1_PATH)
    assert isinstance(earlier, contracts.Contract) and earlier.version == "contract-v1.1"
    same = ("base_model", "base_revision", "max_lora_rank", "lora_module_pattern", "module_shapes", "max_pages")
    assert all(getattr(WEEKLY, name) == getattr(earlier, name) for name in same)   # the same adapters run under both


@pytest.mark.parametrize("change", [
    {"round_seconds": 604800 + 3600},     # a week of whole days, or a day would be in two weeks
    {"round_offset_seconds": 604800},     # inside one round
    {"settle_seconds": 0},
    {"settle_seconds": 604800},
    {"submission_channel": 256},
    {"submission_fee": 0},
    {"submissions_per_day": 0},
    {"exam_documents": 0},
    {"exam_documents": True},
    {"exam_tiers": [1, 2]},               # what the exam is made of is never in the contract file
    {"exam_captures": None},
    {"margin": 1},
    {"pay": "rank"},
    {"round_blocks": 7200},               # a contract-v1.1 field
    {"first_week": -1},                   # null, or a week number
    {"first_week": "2975"},
    {"first_week": True},
    {"network": ""},
    {"netuid": -1},
    {"max_seconds_per_evaluation": 1199},  # less than 40 documents at 30 s each
    {"exam_documents": 61},               # 61 documents at 30 s each are more than 1,800 s
    {"exam_documents": 60, "max_seconds_per_evaluation": 1799},
])
def test_a_contract_that_cannot_describe_a_week_is_refused(tmp_path, change):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps({**PUBLIC, **change}), encoding="utf-8")
    with pytest.raises(ValueError):
        contracts.load(path)


def test_the_exam_comes_from_the_owners_exam_file_and_nothing_is_drawn_without_one(tmp_path):
    small, path = dataclasses.replace(WEEKLY, exam_documents=4), tmp_path / "exam.json"
    path.write_text(json.dumps(EXAM), encoding="utf-8")
    assert contracts.with_exam(small, path) == dataclasses.replace(small, **{n: EXAM[n] for n in contracts.EXAM_FIELDS})
    pool = benchmark.load_pool([make_week_pool(tmp_path / "pool")])
    assert [len(part) for part in weekly.draw(contracts.with_exam(small, path), pool, 1, 2971)] == [4, 4]
    for use in (lambda: weekly.draw(small, pool, 1, 2971), lambda: weekly.eligible(small, pool[0].entry),
                lambda: weekly.check_documents(small, pool[:4])):
        with pytest.raises(ValueError, match="no exam file is loaded"):   # no default exam: nothing is drawn
            use()
    with pytest.raises(OSError):
        contracts.with_exam(small, tmp_path / "missing.json")
    with pytest.raises(ValueError, match="has no weekly exam"):
        contracts.with_exam(contracts.load(contracts.V1_PATH), path)
    path.write_bytes(b"\xff\xfe{")
    with pytest.raises(ValueError, match="not an exam file"):
        contracts.with_exam(small, path)


@pytest.mark.parametrize("change", [
    {"contract": "contract-v1.1"},        # the exam of another contract
    {"contract": None},
    {"exam_tiers": []},
    {"exam_tiers": [1, 1]},
    {"exam_tiers": [21]},
    {"exam_tiers": [[1], 2]},
    {"exam_country": ""},
    {"documents_per_tier": 0},
    {"documents_per_tier": 2.0},
    {"exam_captures": [0]},               # one count for each exam tier
    {"exam_captures": [0, 3]},            # at most documents_per_tier
    {"exam_captures": [0, -1]},
    {"exam_captures": [0, True]},
    {"exam_captures": 1},
    {"exam_tiers": [1, 2, 3], "exam_captures": [0, 0, 0]},   # 6 documents, and the contract's exam has 4
    {"seed": 1},                          # a field no exam file has
    {"exam_captures": ...},               # a field missing
])
def test_an_exam_file_that_is_not_an_exam_of_the_contract_is_refused(tmp_path, change):
    path = tmp_path / "exam.json"
    path.write_text(json.dumps({k: v for k, v in {**EXAM, **change}.items() if v is not ...}), encoding="utf-8")
    with pytest.raises(ValueError):
        contracts.with_exam(dataclasses.replace(WEEKLY, exam_documents=4), path)


@pytest.mark.parametrize("text", ["", "{", "[]", "null", '"exam"'])
def test_a_file_that_is_no_exam_file_is_refused(tmp_path, text):
    path = tmp_path / "exam.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="not an exam file"):
        contracts.with_exam(dataclasses.replace(WEEKLY, exam_documents=4), path)


def test_each_week_draws_an_exam_and_a_confirmation_from_originals_of_its_country(tmp_path):
    pool = benchmark.load_pool([make_week_pool(tmp_path)])
    exam, confirm = weekly.draw(SMALL, pool, 1, 2971)
    assert [weekly.tier_of(d.entry) for d in exam] == [1, 1, 2, 2] == [weekly.tier_of(d.entry) for d in confirm]
    assert not {d.id for d in exam} & {d.id for d in confirm}
    assert all(weekly.capture_of(d.entry) == "original" and d.id.startswith("zz-t") for d in exam + confirm)
    again = weekly.draw(SMALL, list(reversed(pool)), 1, 2971)
    assert [[d.id for d in part] for part in again] == [[d.id for d in exam], [d.id for d in confirm]]
    assert len({tuple(d.id for d in weekly.draw(SMALL, pool, 1, week)[0]) for week in range(2971, 2991)}) > 1
    assert len({tuple(d.id for d in weekly.draw(SMALL, pool, 1, 2971, f"0x{n:02x}")[0]) for n in range(20)}) > 1
    weekly.check_documents(SMALL, exam)
    with pytest.raises(ValueError):
        weekly.check_documents(SMALL, exam[:3])
    with pytest.raises(ValueError, match="too few"):
        weekly.draw(dataclasses.replace(SMALL, documents_per_tier=3), pool, 1, 2971)


def invoice(key: str, tier: int, *kinds: str) -> list:
    """One invoice's documents in a pool, each "original", "scan" or "photo"."""
    return [benchmark.Document({"document_id": key if kind == "original" else f"{key}-{kind}", "country": "ZZ",
                                "difficulty": f"tier{tier:02d}", "parent_document_id": None if kind == "original"
                                else key, "augmentation": [] if kind == "original" else ["print", f"{kind}:x"]},
                               {}, [], [], root=key) for kind in kinds]


def test_originals_scans_and_photos_are_told_apart_by_parent_and_steps():
    assert weekly.capture_of({"parent_document_id": None, "augmentation": []}) == "original"
    assert weekly.capture_of({"parent_document_id": "a", "augmentation": ["print", "scan:fax-fine", "bilevel"]}) == "scan"
    assert weekly.capture_of({"parent_document_id": "a", "augmentation": ["scan:300dpi", "photo:handheld"]}) == "photo"
    assert weekly.capture_of({"parent_document_id": "a", "augmentation": ["rotate:3", "jpeg:40"]}) is None
    assert weekly.capture_of({"parent_document_id": None, "augmentation": ["scan:300dpi"]}) is None  # names no original
    assert weekly.capture_of({"parent_document_id": None, "augmentation": ["template:x"]}) is None


def test_a_week_draws_as_many_scans_and_photos_as_its_contract_says_and_one_document_per_invoice(tmp_path):
    pool = benchmark.load_pool([make_week_pool(tmp_path, captured=4)])
    exam, confirm = weekly.draw(CAPTURED, pool, 1, 2971)
    for part in (exam, confirm):
        assert [weekly.tier_of(d.entry) for d in part] == [1, 1, 2, 2]
        assert sorted((weekly.tier_of(d.entry), weekly.capture_of(d.entry)) for d in part if
                      weekly.capture_of(d.entry) == "original") == [(1, "original")]
    assert len({weekly.invoice_of(d) for d in exam + confirm}) == 8
    weekly.check_week(CAPTURED, exam, confirm)
    again = weekly.draw(CAPTURED, list(reversed(pool)), 1, 2971)
    assert [[d.id for d in part] for part in again] == [[d.id for d in exam], [d.id for d in confirm]]
    seen = {d.id for week in range(2971, 3011) for part in weekly.draw(CAPTURED, pool, 1, week) for d in part}
    assert {weekly.capture_of(d.entry) for d in pool if d.id in seen} == {"original", "scan", "photo"}
    assert not any(name.startswith("de-") or name.endswith("-copy") or "easy" in name for name in seen)
    with pytest.raises(ValueError, match="not an exam"):   # originals only
        weekly.check_documents(CAPTURED, weekly.draw(SMALL, pool, 1, 2971)[0])
    with pytest.raises(ValueError, match="not an exam"):   # the scans and photos the contract counts, in other tiers
        weekly.check_documents(dataclasses.replace(CAPTURED, exam_captures=[2, 1]), exam)
    with pytest.raises(ValueError, match="share an invoice"):
        weekly.check_week(CAPTURED, exam, exam)
    altered = next(d for d in pool if d.id == "zz-t01-1-copy")
    with pytest.raises(ValueError, match="not an exam"):   # an altered copy in place of the original
        weekly.check_documents(CAPTURED, [altered if weekly.capture_of(d.entry) == "original" else d for d in exam])


def test_an_invoice_with_both_an_original_and_a_capture_serves_whichever_its_tier_is_short_of():
    tier2 = [d for i in range(4) for d in invoice(f"t2-{i}", 2, "photo")]
    for tier1 in ([d for i in range(4) for d in invoice(f"t1-{i}", 1, "original", "scan", "photo")],
                  invoice("a", 1, "scan") + invoice("b", 1, "photo")      # just enough: c and d are the originals
                  + invoice("c", 1, "original", "scan") + invoice("d", 1, "original", "photo")):
        for week in range(2971, 3011):
            exam, confirm = weekly.draw(CAPTURED, tier1 + tier2, 1, week)
            weekly.check_week(CAPTURED, exam, confirm)
    with pytest.raises(ValueError, match="not an exam"):        # an original and its own scan
        weekly.check_documents(CAPTURED, invoice("x", 1, "original", "scan") + tier2[:2])
    one_original = invoice("a", 1, "scan") + invoice("b", 1, "scan") + invoice("c", 1, "original", "photo")
    with pytest.raises(ValueError, match="difficulty 1 needs 2 scans or photos and 2 originals, each of another invoice, "
                                         "and has 3 invoices with a scan or photo and 1 with an original, 3 in all"):
        weekly.draw(CAPTURED, one_original + tier2, 1, 2971)
    # An invoice with documents in two tiers is drawn in the lower only: its tier-2 photo is not one of tier 2's.
    spread = invoice("a", 1, "scan") + invoice("b", 1, "scan") + invoice("c", 1, "original") + invoice("d", 1, "original")
    assert weekly.draw(CAPTURED, spread + tier2, 1, 2971)
    with pytest.raises(ValueError, match="difficulty 2 needs 4 scans or photos and 0 originals"):
        weekly.draw(CAPTURED, spread + invoice("d", 2, "photo") + tier2[1:], 1, 2971)


# --- the rules that settle a week ---------------------------------------------------------------------------------

def doc(i: int, answer, right: bool = False) -> dict:
    return {"id": f"d{i}", "answer": answer, "right": right}


def test_a_pack_answering_as_an_earlier_one_wherever_they_could_differ_copies_it():
    base, earlier = [doc(i, "base") for i in range(8)], [doc(i, f"x{i}") for i in range(8)]
    assert weekly.same_answers([doc(i, f"x{i}") for i in range(8)], earlier, base)
    assert weekly.same_answers([doc(i, f"x{i}") for i in range(5)], earlier, base)      # five documents are enough
    assert not weekly.same_answers([doc(i, f"x{i}") for i in range(7)] + [doc(7, "y")], earlier, base)
    right = [doc(i, "r", True) for i in range(4)]       # right answers tell nothing...
    assert not weekly.same_answers(right + earlier[4:], right + earlier[4:], base)
    kept = [doc(i, "base") for i in range(4)] + earlier[4:]   # ...nor do the base model's mistakes, kept by both
    assert not weekly.same_answers(kept, kept, base)
    silent = [doc(i, None) for i in range(8)]           # ...nor documents left without an answer
    assert not weekly.same_answers(silent, silent, base)


def test_shares_go_to_hotkeys_beating_the_base_model_by_more_than_the_margin():
    scores = {"alice": 0.80, "bob": 0.60, "carol": 0.51, "dave": 0.40}
    score = dataclasses.replace(SMALL, pay="score")
    assert weekly.shares(score, scores, 0.50) == pytest.approx({"alice": 0.80 / 1.40, "bob": 0.60 / 1.40})
    assert SMALL.pay == "gain"                                      # the shipped contract pays by gain
    assert weekly.shares(SMALL, scores, 0.50) == pytest.approx({"alice": 0.30 / 0.40, "bob": 0.10 / 0.40})
    eighth = dataclasses.replace(SMALL, margin=0.125)
    assert weekly.shares(eighth, {"alice": 0.625}, 0.5) == {}    # beating it by exactly the margin is not enough
    assert weekly.shares(SMALL, {}, 0.5) == {}


# --- receipts -----------------------------------------------------------------------------------------------------

def test_a_receipt_names_its_commitment_by_the_hash_of_its_encoding():
    assert [chains.compact(n) for n in (0, 1, 63, 64, 16383, 16384)] == [
        b"\x00", b"\x04", b"\xfc", b"\x01\x01", b"\xfd\xff", b"\x02\x00\x01\x00"]
    # the number of fields, compact; then each field as a Raw<n> whose tag is n + 1, and its bytes
    assert chains.content_hash([b"abc"]) == "0x" + hashlib.blake2b(b"\x04\x04abc", digest_size=32).hexdigest()
    raw = b"alice/adapter@" + b"a" * 40 + b":" + b"b" * 32
    stored = {"deposit": 0, "block": 7, "info": {"fields": [{f"Raw{len(raw)}": "0x" + raw.hex()}]}}
    assert chains.stored_text(stored, 7, chains.content_hash([raw])) == raw.decode()
    assert chains.stored_text(stored, 8, chains.content_hash([raw])) is None          # written in another block
    assert chains.stored_text(stored, 7, chains.content_hash([b"other"])) is None     # not what was paid for
    two = {"block": 7, "info": {"fields": [{"Raw1": "0x61"}, {"Raw1": "0x62"}]}}
    assert chains.stored_text(two, 7, chains.content_hash([b"a", b"b"])) is None        # not one text
    assert chains.raw_fields({"fields": [{"Raw3": [97, 98, 99]}]}) == [b"abc"]
    assert chains.raw_fields({"fields": [{"Sha256": "0x00"}]}) is None
    assert chains.raw_fields({"fields": [{"Raw129": "0x" + "00" * 129}]}) is None


def test_receipts_are_read_from_the_events_of_each_block():
    raw = b"alice/adapter@" + b"a" * 40 + b":" + b"b" * 32
    burned = {"netuid": 7, "mecid": 0, "channel": 1, "hotkey": "alice", "coldkey": "alice-cold", "tao": FEE,
              "alpha_recycled": 5, "new_price": 1, "seq": 4, "content_hash": chains.content_hash([raw])}

    def event(module: str, name: str, attributes: dict) -> dict:
        return {"phase": "ApplyExtrinsic", "extrinsic_idx": 1, "event": {}, "module_id": module, "event_id": name,
                "attributes": attributes}

    events = {10: [event("System", "ExtrinsicSuccess", {}), event("Commitments", "CommitmentBurned", burned),
                   event("Commitments", "CommitmentBurned", {**burned, "netuid": 8}),     # another subnet
                   event("Commitments", "CommitmentBurned", {**burned, "channel": 2}),    # another channel
                   event("Commitments", "CommitmentBurned", {**burned, "mecid": 1})],     # another mechanism
              11: [event("Commitments", "CommitmentBurned", {**burned, "hotkey": "bob", "coldkey": "bob-cold",
                                                             "seq": 5})]}
    stored = {(7, "alice", 1, 10): {"deposit": 0, "block": 10, "info": {"fields": [{f"Raw{len(raw)}": raw}]}},
              (7, "bob", 1, 11): {"deposit": 0, "block": 11, "info": {"fields": [{"Raw1": "0x79"}]}}}

    async def query(name, params, block=None):
        if name == ("System", "Events"):
            return events.get(block, [])
        assert name == ("Commitments", "ChannelCommitmentOf")
        return stored.get((*params, block))

    async def timestamp(block=None):
        return datetime.fromtimestamp(FIRST + 12 * block, timezone.utc)

    chain = bittensor_chain(SimpleNamespace(query=query, timestamp=timestamp))
    assert chain.paid_commitments(9, 12, 1) == [
        PaidCommitment(10, 1, FIRST + 120, 4, "alice", "alice-cold", FEE, raw.decode()),
        PaidCommitment(11, 0, FIRST + 132, 5, "bob", "bob-cold", FEE, None)]   # its text is not what it paid for


def test_the_finalized_head_and_block_hashes_come_from_the_node(tmp_path):
    async def finalized_block():
        return 97

    async def block_info(block=None):
        return None if block > 100 else SimpleNamespace(hash=f"0x{block:064x}")

    chain = bittensor_chain(SimpleNamespace(finalized_block=finalized_block, block_info=block_info))
    assert chain.finalized() == 97 and chain.block_hash(5) == "0x" + "0" * 63 + "5"
    with pytest.raises(RuntimeError):
        chain.block_hash(101)
    first, second = FakeChain(tmp_path / "first.json"), FakeChain(tmp_path / "second.json")
    first.data["block"], second.data["block"] = 100, 90
    both = chains.CheckedChain(first, second)
    assert both.finalized() == 87 and both.block_hash(50) == first.block_hash(50)   # what both hold final
    second.data["genesis"] = 1                                                     # a node of another chain
    with pytest.raises(chains.ChainMismatch):
        both.block_hash(50)


# --- the validator ------------------------------------------------------------------------------------------------

def test_a_node_that_no_longer_holds_a_week_old_block_is_refused(world):
    chain = at(world, WEEK_BLOCKS + 500)
    validator.require_past_blocks(chain, SMALL)      # a node that keeps every block's state, as an archive node does
    chain.data["keeps_from"] = WEEK_BLOCKS           # one that keeps its last blocks' state only, as a pruned node does
    with pytest.raises(SystemExit, match="archive node"):
        validator.require_past_blocks(chain, SMALL)


def test_packs_are_scored_as_they_come_and_the_week_settles_on_the_confirmation(world, now):
    w, calls = world, []
    eng, state = engine(w.pool, by_fill({1: 1, 2: 0, 3: 2}), calls), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a1", make_adapter(w.tmp / "a1", fill=1), 100)
    assert step(w, 110, eng, state) == {}                      # within its grace period: not read yet
    assert packs(state)["100-0"]["status"] == "queued" and not calls
    step(w, 200, eng, state)
    first = packs(state)["100-0"]
    assert first["status"] == "scored" and first["confirmed"] is not None  # its hotkey's best so far: confirmed
    record = state.weeks["2971"]
    drawn = weekly.draw(SMALL, w.pool, 1, 2971, FakeChain(w.chain).block_hash(0))  # block 0 starts the week
    assert [[d.id for d in part] for part in drawn] == [record["exam"], record["confirm"]]
    assert [d for _, d in calls] == record["exam"] + record["confirm"] + record["exam"] + record["confirm"]
    assert now.last["kind"] == "exam" and now.last["miner"] == "alice" and now.last["score_micro"] is not None
    assert set(now.last) == status.RESULT | set(status.PACK)    # its final score only: no document's, no base model's
    assert (now.last["committed_block"], now.last["event"]) == (100, 0)   # the pack, by its receipt
    pay(w, "alice", "alice/a2", make_adapter(w.tmp / "a2", fill=2), 300)   # better: confirmed too
    pay(w, "alice", "alice/a3", make_adapter(w.tmp / "a3", fill=3), 310)   # not her best: not confirmed
    calls.clear()
    step(w, 400, eng, state)
    assert packs(state)["300-0"]["confirmed"] is not None and packs(state)["310-0"]["confirm"] is None
    assert len(calls) == 3 * 4 and now.last["miner"] == "alice" and now.last["kind"] == "exam"
    assert now.last["committed_block"] == 310                       # the last result shown: 300's confirmation is not
    assert state.settled == {} and FakeChain(w.chain).data["weights"] == {}  # nothing is paid before the settle
    assert step(w, WEEK_BLOCKS + 2, eng, state) == {}          # closed, but its last blocks are not read yet
    assert state.weeks["2971"]["settled"] is None
    assert step(w, WEEK_BLOCKS + 10, eng, state) == {1: 1.0}
    settled = state.weeks["2971"]["settled"]
    assert settled["entries"] == {"alice": packs(state)["300-0"]["confirmed"]} and settled["shares"] == {"alice": 1.0}
    assert state.settled_round == 2971 and now.settled_round == 2971
    assert FakeChain(w.chain).data["weights"] == {"1": 1.0}
    assert not list((w.tmp / "work").iterdir())               # downloads are deleted once scored


def keys_in(value) -> set:
    """Every key of a heartbeat body, at any depth."""
    return set(value).union(*(keys_in(v) for v in value.values())) if isinstance(value, dict) else set()


def test_how_each_document_ran_stays_in_the_state_and_out_of_every_heartbeat(world, now, monkeypatch):
    w, bodies = world, []
    for name in ("week", "set", "resume", "begin", "advance", "end", "refused"):
        def record(*args, _method=getattr(now, name), **kwargs):
            found = _method(*args, **kwargs)
            bodies.append(now.body("validator", "0.2.1", 1_800_000_000))   # what a heartbeat would send now
            return found
        monkeypatch.setattr(now, name, record)

    class Reporting(EchoEngine):   # as the GPU engine reports its answers: time, tokens, how each ended, its batch
        def run(self, adapter_dir, requests):
            return [dataclasses.replace(r, seconds=2.5, tokens=40, finish="stop", batch=0)
                    for r in super().run(adapter_dir, requests)]

    eng, state = Reporting(engine(w.pool, by_fill({1: 1})).answer), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), 100)
    step(w, 200, eng, state)
    assert step(w, WEEK_BLOCKS + 10, eng, state) == {1: 1.0}
    ran = {"seconds": 2.5, "tokens": 40, "finish": "stop", "timed_out": False, "batch": 0}
    saved = validator.State(w.tmp / "state.json").weeks["2971"]
    pack = saved["packs"]["100-0"]
    documents = saved["base"]["exam"] + saved["base"]["confirm"] + pack["exam"] + pack["confirm"]
    assert len(documents) == 4 * 4 and all({name: d[name] for name in ran} == ran for d in documents)
    assert any(body.get("last_result", {}).get("miner") == "alice" for body in bodies)   # the pack's result was sent
    assert all(not keys_in(body) & set(ran) for body in bodies)                         # and nothing of how it ran


def test_a_validator_updated_during_a_week_draws_it_again_and_scores_it_again(world, now):
    w, calls = world, []
    w.pool = benchmark.load_pool([make_week_pool(w.tmp / "captured", captured=4)])
    eng, state = engine(w.pool, by_fill({1: 1, 2: 0}), calls), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a1", make_adapter(w.tmp / "a1", fill=1), 100)
    step(w, 200, eng, state)                                   # under a contract that draws originals only
    before = [state.weeks["2971"]["exam"], state.weeks["2971"]["confirm"]]
    pay(w, "bob", "bob/b1", make_adapter(w.tmp / "b1", fill=2), 300)
    calls.clear()
    step(w, 400, eng, state, contract=CAPTURED)                # updated to one that draws scans and photos too
    record = state.weeks["2971"]
    drawn = weekly.draw(CAPTURED, w.pool, 1, 2971, FakeChain(w.chain).block_hash(0))
    assert [[d.id for d in part] for part in drawn] == [record["exam"], record["confirm"]] != before
    assert all(pack["status"] == "scored" for pack in packs(state).values()) and record["base"] is not None
    assert sorted(d for fill, d in calls if fill == 1) == sorted(record["exam"] + record["confirm"])  # alice's again
    with pytest.raises(ValueError, match="not an exam"):        # with no way to draw it again, a week is refused
        validator.week_documents(SMALL, 1, record, {d.id: d for d in w.pool})


def test_a_week_waits_for_the_packs_it_queued(world, now):
    w = world
    eng, state = engine(w.pool), validator.State(w.tmp / "state.json")
    step(w, 50, eng, state)                                    # the validator runs from the start of the week
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), WEEK_BLOCKS - 5)   # paid in its last minute
    assert step(w, WEEK_BLOCKS + 10, eng, state) == {}         # within its grace period: the week waits for it
    assert state.weeks["2971"]["settled"] is None and packs(state)[f"{WEEK_BLOCKS - 5}-0"]["status"] == "queued"
    assert step(w, WEEK_BLOCKS + 30, eng, state) == {1: 1.0}
    assert state.weeks["2971"]["settled"]["shares"] == {"alice": 1.0} and "2972" in state.weeks


def test_a_week_settles_without_the_packs_it_could_not_run_in_time(world, shown, monkeypatch):
    w = world
    eng, state = engine(w.pool), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), 100)
    pay(w, "bob", "bob/b", make_adapter(w.tmp / "b", fill=2), 120)
    run = validator.run_pack

    def busy(chain, hub, engine, contract, state, record, key, *rest):   # bob's pack never gets its turn
        return False if key == "120-0" else run(chain, hub, engine, contract, state, record, key, *rest)

    monkeypatch.setattr(validator, "run_pack", busy)
    step(w, 200, eng, state)
    assert packs(state)["100-0"]["status"] == "scored" and packs(state)["120-0"]["status"] == "queued"
    settle = (weekly.settle_time(SMALL, 2971) - FIRST) // 12
    late = settle + validator.LATE_SECONDS // 12
    assert step(w, settle + 10, eng, state) == {}               # the week waits for bob's pack...
    assert step(w, late - 1, eng, state) == {}
    assert packs(state)["120-0"]["status"] == "queued"
    assert step(w, late, eng, state) == {1: 1.0}                # ...until LATE_SECONDS after its settle time
    bob = packs(state)["120-0"]
    assert bob["status"] == "failed" and "not run" in bob["error"]
    assert ends(shown) == {("alice", 100, "exam"), ("bob", 120, "failed")}   # every pack ends with a result
    assert state.weeks["2971"]["settled"]["entries"] == {"alice": packs(state)["100-0"]["confirmed"]}


def test_three_paid_submissions_a_utc_day_per_hotkey(world, now, shown):
    w = world
    chain = FakeChain(w.chain)
    chain.data["coldkeys"] = {"alice": "shared", "bob": "shared"}   # two hotkeys of one coldkey
    chain.save()
    for i, block in enumerate((10, 20, 30, DAY_BLOCKS - 1)):         # the fourth in the last block of the day
        pay(w, "alice", f"alice/d{i}", make_adapter(w.tmp / f"d{i}", fill=10 + i), block)
    pay(w, "alice", "alice/next", make_adapter(w.tmp / "next", fill=20), DAY_BLOCKS)   # midnight: a new day
    for i in range(3):
        pay(w, "bob", f"bob/b{i}", make_adapter(w.tmp / f"b{i}", fill=30 + i), 40 + i)  # bob has three of his own
    chain = FakeChain(w.chain)
    chain.data["prices"] = {"1": 0}                                   # a commitment that paid nothing...
    chain.save()
    pay(w, "carol", "carol/free", make_adapter(w.tmp / "free", fill=40), 50)
    state = validator.State(w.tmp / "state.json")
    step(w, DAY_BLOCKS + 30, engine(w.pool), state)
    found = packs(state)
    assert [k for k, p in found.items() if p["refused"] == "over_daily_limit"] == [f"{DAY_BLOCKS - 1}-0"]
    assert found[f"{DAY_BLOCKS - 1}-0"]["status"] == "refused"       # and what it paid is not refunded
    assert ("alice", DAY_BLOCKS - 1, "over_daily_limit") in ends(shown)   # the heartbeat names the pack refused
    assert found[f"{DAY_BLOCKS}-0"]["status"] == "scored"
    assert sum(p["hotkey"] == "bob" and p["status"] == "scored" for p in found.values()) == 3
    assert not any(p["hotkey"] == "carol" for p in found.values())    # ...is no submission
    assert now.paid_today == {"alice": 1}                             # the day under way
    assert validator.paid_today(state, FIRST) == {"alice": 4, "bob": 3}


def test_the_same_weights_from_another_hotkey_are_refused_unscored(world, now, shown):
    w, calls = world, []
    eng, state = engine(w.pool, calls=calls), validator.State(w.tmp / "state.json")
    adapter = make_adapter(w.tmp / "a", fill=1)
    pay(w, "alice", "alice/a", adapter, 100)
    pay(w, "bob", "bob/a", adapter, 120)                       # alice's weights, committed later by bob
    pay(w, "alice", "alice/again", adapter, 130)               # alice's own package once more: scored once
    step(w, 200, eng, state)
    assert {fill for fill, _ in calls} == {None, 1} and len(calls) == 4 * 4
    bob = packs(state)["120-0"]
    assert (bob["status"], bob["refused"], bob["copy_of"]) == ("refused", "copy", "alice")
    assert ends(shown) == {("alice", 100, "exam"), ("bob", 120, "copy"), ("alice", 130, "exam")}
    first, again = ({k: v for k, v in r.items() if k not in ("committed_block", "finished_at")}
                    for block in (100, 130) for r in shown if r.get("committed_block") == block)
    assert again == first                                      # every field but the pack and the time
    assert packs(state)["130-0"]["score"] == packs(state)["100-0"]["score"]   # her package's result, shown again
    assert step(w, WEEK_BLOCKS + 10, eng, state) == {1: 1.0}


def test_a_pack_that_answers_as_an_earlier_one_counts_for_nothing(world, now):
    w = world
    eng, state = engine(w.pool, by_fill({1: 1, 2: 1})), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), 100)
    pay(w, "bob", "bob/b", make_adapter(w.tmp / "b", fill=2), 120)   # other weights, the same mistakes
    step(w, 200, eng, state)
    assert packs(state)["120-0"]["status"] == "scored"         # found only when the week settles
    assert step(w, WEEK_BLOCKS + 10, eng, state) == {1: 1.0}
    bob = packs(state)["120-0"]
    assert (bob["status"], bob["refused"], bob["copy_of"]) == ("refused", "copy", "alice")
    assert state.weeks["2971"]["settled"]["entries"] == {"alice": packs(state)["100-0"]["confirmed"]}


def test_an_author_submitting_again_keeps_the_place_of_the_first_submission(world, now):
    w = world
    eng, state = engine(w.pool, by_fill({1: 1, 2: 1})), validator.State(w.tmp / "state.json")
    adapter = make_adapter(w.tmp / "a", fill=1)
    pay(w, "alice", "alice/a", adapter, 100)
    step(w, 200, eng, state)
    pay(w, "bob", "bob/b", make_adapter(w.tmp / "b", fill=2), WEEK_BLOCKS + 100)   # early in the next week...
    pay(w, "alice", "alice/again", adapter, WEEK_BLOCKS + 200)                       # ...before alice is back
    step(w, 2 * WEEK_BLOCKS + 10, eng, state)
    later = state.weeks["2972"]
    assert later["settled"]["entries"] == {"alice": packs(state, 2972)[f"{WEEK_BLOCKS + 200}-0"]["confirmed"]}
    assert packs(state, 2972)[f"{WEEK_BLOCKS + 100}-0"]["copy_of"] == "alice"


def test_a_hotkey_whose_best_pack_proves_a_copy_keeps_its_best_confirmed_one(world, now):
    w = world
    hub, state = Flaky(w.hub.root), validator.State(w.tmp / "state.json")
    eng = engine(w.pool, by_fill({1: 2, 2: 0, 3: 1}))
    shared = make_adapter(w.tmp / "shared", fill=2)
    hub.hidden = {"bob/b"}                                     # bob commits first, but his repo is not public yet
    pay(w, "bob", "bob/b", shared, 50)
    pay(w, "alice", "alice/p1", make_adapter(w.tmp / "p1", fill=1), 100)
    pay(w, "alice", "alice/p2", shared, 110)                   # bob's weights: her best, and confirmed
    pay(w, "alice", "alice/p3", make_adapter(w.tmp / "p3", fill=3), 120)   # better than p1, not confirmed
    step(w, 200, eng, state, hub=hub)
    found = packs(state)
    assert found["50-0"]["status"] == "queued" and found["110-0"]["confirmed"] is not None
    assert found["100-0"]["score"] < found["120-0"]["score"] < found["110-0"]["score"]
    assert found["120-0"]["confirm"] is None
    hub.hidden = set()
    step(w, 300, eng, state, hub=hub)
    weights = step(w, WEEK_BLOCKS + 10, eng, state, hub=hub)
    found = packs(state)
    assert (found["110-0"]["status"], found["110-0"]["copy_of"]) == ("refused", "bob")
    assert state.weeks["2971"]["settled"]["entries"] == {"alice": found["100-0"]["confirmed"],
                                                         "bob": found["50-0"]["confirmed"]}
    assert set(weights) == {1, 2} and weights[2] > weights[1]


def test_a_week_nobody_wins_keeps_the_last_shares(world, now):
    w = world
    eng, state = engine(w.pool, by_fill({1: 0, 9: None})), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), 100)
    step(w, 200, eng, state)
    assert step(w, WEEK_BLOCKS + 10, eng, state) == {1: 1.0}
    pay(w, "bob", "bob/b", make_adapter(w.tmp / "b", fill=9), WEEK_BLOCKS + 100)   # no better than the base model
    assert step(w, 2 * WEEK_BLOCKS + 10, eng, state) == {1: 1.0}
    assert state.weeks["2972"]["settled"]["shares"] == {} and state.settled_round == 2972
    assert state.settled == {"alice": 1.0}


def test_a_repo_that_stays_unreadable_scores_nothing_unless_the_hub_is_down(world, shown):
    w = world
    hub, eng, state = Flaky(w.hub.root), engine(w.pool), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), 100)
    pay(w, "bob", "bob/b", make_adapter(w.tmp / "b", fill=2), 120)
    hub.hidden = {"bob/b"}                                     # bob never makes it public
    step(w, 200, eng, state, hub=hub)
    assert packs(state)["120-0"]["status"] == "queued" and packs(state)["120-0"]["since"] == 200
    hub.down = {"alice/a", "bob/b"}                            # then Hugging Face itself is down
    step(w, 200 + WEEKLY.max_retry_blocks, eng, state, hub=hub)
    assert packs(state)["120-0"]["status"] == "queued"         # an outage blames nobody: its time starts again
    assert packs(state)["120-0"]["since"] == 200 + WEEKLY.max_retry_blocks
    hub.down = set()
    step(w, 200 + 2 * WEEKLY.max_retry_blocks, eng, state, hub=hub)
    assert packs(state)["120-0"]["status"] == "failed" and "kept failing" in packs(state)["120-0"]["error"]
    assert ends(shown) == {("alice", 100, "exam"), ("bob", 120, "failed")}


def test_every_pack_that_scores_nothing_for_good_ends_with_a_failed_result(world, shown):
    w = world
    confirm = {d.id for d in weekly.draw(SMALL, w.pool, 1, 2971, FakeChain(w.chain).block_hash(0))[1]}
    eng = engine(w.pool, rejects=lambda folder, document: fill_of(folder) == 3 and document in confirm)
    at(w, 90).commit_paid("not a submission", 1, FEE, hotkey="carol")                      # names no package
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), 100)
    pay(w, "bob", "bob/b", make_adapter(w.tmp / "b", fill=2, peft_type="IA3"), 110)       # fails the checks
    pay(w, "dave", "dave/d", make_adapter(w.tmp / "d", fill=3), 120)                      # its confirmation fails
    state = validator.State(w.tmp / "state.json")
    step(w, 200, eng, state)
    found = packs(state)
    assert {k: (p["status"], (p["error"] or "")[:12]) for k, p in found.items()} == {
        "90-0": ("failed", "the commitme"), "100-0": ("scored", ""), "110-0": ("failed", "package: pef"),
        "120-0": ("failed", "evaluation f")}
    assert ends(shown) == {("carol", 90, "failed"), ("alice", 100, "exam"), ("bob", 110, "failed"),
                           ("dave", 120, "exam"), ("dave", 120, "failed")}   # dave's exam result, then its end
    assert shown[-1]["miner"] == "dave" and shown[-1]["refused"] == "failed" and shown[-1]["event"] == 0


def test_a_near_copy_of_another_hotkeys_package_is_refused_before_it_runs(world, now):
    pytest.importorskip("numpy")
    from pecunia import duplicates
    from tests.helpers import lora_package, random_lora
    w, calls = world, []
    original = random_lora(1)
    pay(w, "alice", "alice/a", lora_package(w.tmp / "a", original, fill=1), 100)
    stronger = {module: (b * 3, a) for module, (b, a) in original.items()}   # the same adapter, three times as strong
    pay(w, "bob", "bob/b", lora_package(w.tmp / "b", stronger, fill=2), 120)
    state = validator.State(w.tmp / "state.json")
    gate = duplicates.Gate(w.tmp / "sketches", SMALL, state.secret)
    step(w, 200, engine(w.pool, calls=calls), state, gate=gate)
    assert {fill for fill, _ in calls} == {None, 1}
    bob = packs(state)["120-0"]
    assert (bob["status"], bob["refused"], bob["copy_of"]) == ("refused", "copy", "alice")
    assert now.last["miner"] == "bob" and now.last["refused"] == "copy" and now.last["copy_of"] == "alice"


# --- the command line ---------------------------------------------------------------------------------------------

def test_the_miner_pays_for_each_submission_and_never_for_one_past_the_days_limit(world, capsys):
    w = world
    common = ["--wallet.hotkey", "alice", "--fake-chain", str(w.chain), "--local-hub", str(w.hub.root),
              "--contract", contract_file(w.tmp, first_week=2971)]
    at(w, 100)
    for i in range(3):
        assert miner.main(["submit", str(make_adapter(w.tmp / f"m{i}", fill=40 + i)), "--repo", f"alice/m{i}",
                           *common]) == 0
    out = capsys.readouterr().out
    assert "paying 0.15 TAO from the coldkey for a commitment on channel 1" in out and "week 2971" in out
    assert [r["tao"] for r in FakeChain(w.chain).data["paid"]] == [FEE] * 3
    fourth = ["submit", str(make_adapter(w.tmp / "m3", fill=43)), "--repo", "alice/m3", *common]
    with pytest.raises(SystemExit, match="the most a UTC day allows"):
        miner.main(fourth)
    assert len(FakeChain(w.chain).data["paid"]) == 3 and not (w.hub.root / "alice" / "m3").exists()
    at(w, DAY_BLOCKS)                                           # the next UTC day
    assert miner.main(fourth) == 0
    assert miner.main(["status", *common]) == 0
    out = capsys.readouterr().out
    assert "alice/m3@" in out and "paid submissions today (UTC): 1 of 3" in out
    assert miner.main(["publish", "--repo", "alice/m3", *common]) == 0       # its paid commitment names the repo
    with pytest.raises(SystemExit, match="does not name it"):
        miner.main(["publish", "--repo", "alice/m0", *common])               # replaced by a later one


class BusyNode(FakeChain):
    """A node that refuses its first `refusals` reads of receipts with `error`, as a busy public endpoint refuses an
    address that sent too many requests."""

    def __init__(self, path, refusals: int, error: Exception | None = None, **kwargs):
        super().__init__(path, **kwargs)
        self.refusals, self.reads = refusals, []
        self.error = error or RuntimeError("server rejected WebSocket connection: HTTP 429")

    def paid_commitments(self, start: int, end: int, channel: int):
        self.reads.append((start, end))
        if self.refusals:
            self.refusals -= 1
            raise self.error
        return super().paid_commitments(start, end, channel)


def test_the_daily_check_waits_out_a_busy_node_and_reads_each_stretch_once(world, monkeypatch):
    w, waits = world, []
    monkeypatch.setattr(miner, "time", SimpleNamespace(sleep=waits.append))
    for hotkey, block in (("alice", 100), ("bob", 700), ("alice", 1300)):
        pay(w, hotkey, f"{hotkey}/b{block}", make_adapter(w.tmp / f"b{block}", fill=block % 250), block)
    at(w, 1500)
    node = BusyNode(w.chain, 2, hotkey="alice")
    assert miner.paid_today(node, WEEKLY) == 2
    assert waits == list(miner.PATIENCE[:2])                          # it waited, longer the second time
    assert node.reads == [(0, 599)] * 3 + [(600, 1199), (1200, 1500)]  # and read no stretch twice once it had it


def test_submit_pays_nothing_while_the_node_keeps_refusing_and_retries_nothing_else(world, monkeypatch):
    w, waits = world, []
    monkeypatch.setattr(miner, "time", SimpleNamespace(sleep=waits.append))
    error = RuntimeError("server rejected WebSocket connection: HTTP 429")

    def busy(path, hotkey=None):
        return BusyNode(path, 99, error, hotkey=hotkey)

    monkeypatch.setattr(miner.chains, "FakeChain", busy)
    at(w, 100)
    submit = ["submit", str(make_adapter(w.tmp / "m", fill=7)), "--repo", "alice/m", "--wallet.hotkey", "alice",
              "--fake-chain", str(w.chain), "--local-hub", str(w.hub.root),
              "--contract", contract_file(w.tmp, first_week=2971)]
    with pytest.raises(SystemExit, match="kept refusing requests from this address as too many"):
        miner.main(submit)
    assert waits == list(miner.PATIENCE)                              # every wait, then it gave up
    assert not FakeChain(w.chain).data.get("paid") and not (w.hub.root / "alice" / "m").exists()
    waits.clear()
    error = RuntimeError("State already discarded for block 1429000")
    with pytest.raises(SystemExit, match="could not be read"):
        miner.main(submit)
    assert waits == [] and not FakeChain(w.chain).data.get("paid")    # any other failure stops it at once


def test_a_refusal_as_one_request_too_many_is_told_from_other_failures():
    class Rejected(Exception):                          # a handshake refused, as a websocket client reports it
        response = SimpleNamespace(status_code=429)

    class ServerError(Exception):
        status_code = 500

    wrapped = RuntimeError("could not reach the chain")
    wrapped.__cause__ = Rejected("server rejected WebSocket connection")
    group = Exception("several failures")
    group.exceptions = [ValueError("no"), RuntimeError("HTTP 429 Too Many Requests")]
    assert all(miner.too_many_requests(e) for e in (Rejected(), wrapped, group))
    assert not any(miner.too_many_requests(e) for e in (
        RuntimeError("State already discarded for block 1429000"), ConnectionRefusedError("connection refused"),
        ServerError("internal error")))


def test_the_validator_runs_the_weekly_contract_from_the_command_line(world, capsys):
    w = world
    manifest = make_week_pool(w.tmp / "full", tiers=range(1, 11), per_tier=8, captured=4)
    exam = w.tmp / "exam.json"   # a test exam of the shipped contract's 40 documents
    exam.write_text(json.dumps({**EXAM, "exam_tiers": list(range(1, 11)), "documents_per_tier": 4,
                                "exam_captures": [1] * 10}), encoding="utf-8")
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), 100)
    closed = ["--netuid", "1", "--benchmark", str(manifest), "--fake-chain", str(w.chain), "--local-hub",
              str(w.hub.root), "--echo-engine", "--once", "--exam-file", str(exam)]
    at(w, WEEK_BLOCKS + 10)
    assert validator.main([*closed, "--state-dir", str(w.tmp / "closed")]) == 0   # the shipped contract: closed
    assert FakeChain(w.chain).data["weights"] == {}
    assert json.loads((w.tmp / "closed" / "state.json").read_text())["weeks"] == {}
    args = [*closed, "--contract", contract_file(w.tmp, first_week=2971), "--state-dir", str(w.tmp / "state")]
    at(w, 200)
    assert validator.main(args) == 0
    assert FakeChain(w.chain).data["weights"] == {}
    at(w, WEEK_BLOCKS + 10)
    assert validator.main(args) == 0
    assert FakeChain(w.chain).data["weights"] == {"1": 1.0}
    with pytest.raises(SystemExit):   # the earlier contract on this state
        validator.main([*closed[:-2], "--state-dir", str(w.tmp / "state"), "--contract", str(contracts.V1_PATH)])
    assert "weekly-contract validator" in capsys.readouterr().err
    with pytest.raises(SystemExit):   # a contract whose competition does not open week 2971, on a state that holds it
        validator.main([*args[:-4], "--contract", contract_file(w.tmp, first_week=2972), *args[-2:]])
    assert "does not open" in capsys.readouterr().err
    chain = FakeChain(w.chain)
    chain.data["keeps_from"] = 100   # a pruned node
    chain.save()
    with pytest.raises(SystemExit, match="archive node"):
        validator.main(args)
    capsys.readouterr()
    with pytest.raises(SystemExit):   # a pool no week of the shipped contract can be drawn from
        validator.main([*args[:3], str(w.manifest), *args[4:-1], str(w.tmp / "other")])
    assert "too few" in capsys.readouterr().err


def test_no_week_is_drawn_without_the_owners_exam_file(world, capsys):
    w = world
    opened = contract_file(w.tmp, first_week=2971, exam_documents=4)
    common = ["--netuid", "1", "--benchmark", str(w.manifest), "--fake-chain", str(w.chain), "--echo-engine",
              "--once", "--state-dir", str(w.tmp / "state"), "--contract", opened]
    good, other = w.tmp / "exam.json", w.tmp / "other.json"
    good.write_text(json.dumps(EXAM), encoding="utf-8")
    other.write_text(json.dumps({**EXAM, "exam_tiers": [1], "documents_per_tier": 4, "exam_captures": [0],
                                 "contract": "contract-v1.4"}), encoding="utf-8")
    for given, said in (([], "--exam-file is required"), (["--exam-file", str(w.tmp / "none.json")], "cannot be used"),
                        (["--exam-file", str(other)], "cannot be used")):
        with pytest.raises(SystemExit):
            validator.main([*common, *given])
        assert said in capsys.readouterr().err
    assert not (w.tmp / "state").exists()                                  # refused before anything started
    with pytest.raises(SystemExit):
        validator.main([*common, "--exam-file", str(good), "--contract", str(contracts.V1_PATH)])
    assert "--exam-file is for the weekly contract" in capsys.readouterr().err
    assert validator.main([*common, "--exam-file", str(good)]) == 0
    evaluate = ["evaluate", str(make_adapter(w.tmp / "a")), "--benchmark", str(w.manifest), "--model-dir",
                str(w.tmp), "--contract", opened]
    for given, said in (([], "evaluate needs --exam-file"), (["--exam-file", str(other)], "cannot be used")):
        with pytest.raises(SystemExit):                                  # nor does the owner's evaluate run without it
            miner.main([*evaluate, *given])
        assert said in capsys.readouterr().err


# --- the opening, the contract's version and its subnet -----------------------------------------------------------

def test_the_competition_is_open_from_the_contracts_first_week_only():
    assert not any(weekly.is_open(WEEKLY, week) for week in (0, 2971, 10**6)) and weekly.opens(WEEKLY) is None
    opening = dataclasses.replace(WEEKLY, first_week=2972)
    assert [weekly.is_open(opening, week) for week in (2971, 2972, 2973)] == [False, True, True]
    assert weekly.opens(opening) == FIRST + 7 * 86400 and weekly.week_of(opening, weekly.opens(opening)) == 2972


def test_the_miner_pays_nothing_while_the_competition_is_closed_or_before_its_first_week(world, capsys):
    w = world
    common = ["--wallet.hotkey", "alice", "--fake-chain", str(w.chain), "--local-hub", str(w.hub.root)]
    opening = contract_file(w.tmp, first_week=2972)
    at(w, 100)                                                       # week 2971
    submit = ["submit", str(make_adapter(w.tmp / "m", fill=5)), "--repo", "alice/m", *common]
    for contract, refusal in ((str(contracts.DEFAULT_PATH), "the competition is closed"),     # the shipped one
                              (opening, "opens 2026-12-22 00:00 UTC, with week 2972")):
        for skip in ([], ["--no-daily-check"]):
            with pytest.raises(SystemExit, match=refusal):
                miner.main([*submit, "--contract", contract, *skip])
    revision = w.hub.upload(make_adapter(w.tmp / "u", fill=6), "alice/u")   # uploaded before: commit pays nothing
    with pytest.raises(SystemExit, match="opens 2026-12-22"):
        miner.main(["commit", str(w.tmp / "u"), "--repo", "alice/u", "--revision", revision, "--contract", opening,
                    *common])
    assert not FakeChain(w.chain).data.get("paid") and not (w.hub.root / "alice" / "m").exists()
    capsys.readouterr()
    assert miner.main(["status", "--no-daily-check", *common]) == 0
    assert miner.main(["status", "--no-daily-check", "--contract", opening, *common]) == 0
    out = capsys.readouterr().out
    assert "the competition is closed" in out and "the competition opens 2026-12-22 00:00 UTC, with week 2972" in out
    at(w, WEEK_BLOCKS)                                               # week 2972 begins
    assert miner.main([*submit, "--contract", opening]) == 0
    assert [r["tao"] for r in FakeChain(w.chain).data["paid"]] == [FEE]


def test_no_receipt_is_read_and_no_week_settles_while_the_competition_is_closed(world, now):
    w = world
    closed = dataclasses.replace(SMALL, first_week=None)
    eng, state = engine(w.pool, by_fill({1: 1})), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=1), 100)   # paid by a miner that skipped the check
    for block in (200, WEEK_BLOCKS + 10, 3 * WEEK_BLOCKS):
        assert step(w, block, eng, state, closed) == {}
    assert state.weeks == {} and state.receipts_upto is None and state.settled_round is None
    assert FakeChain(w.chain).data["weights"] == {} and now.last is None


def test_receipts_before_the_first_week_are_ignored_and_it_is_the_first_week_settled(world, now):
    w = world
    opening = dataclasses.replace(SMALL, first_week=2972)
    eng = engine(w.pool, by_fill({1: 1, 2: 0}))
    state = validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a", make_adapter(w.tmp / "a", fill=2), 100)   # in week 2971, before the first week
    assert step(w, 200, eng, state, opening) == {}
    assert state.weeks == {} and state.receipts_upto is None           # nothing is read before it opens
    pay(w, "bob", "bob/b", make_adapter(w.tmp / "b", fill=1), WEEK_BLOCKS + 100)   # in the first week
    step(w, WEEK_BLOCKS + 200, eng, state, opening)
    assert list(state.weeks) == ["2972"] and list(packs(state, 2972)) == [f"{WEEK_BLOCKS + 100}-0"]
    assert state.receipts_upto >= WEEK_BLOCKS + 100
    assert step(w, 2 * WEEK_BLOCKS + 10, eng, state, opening) == {2: 1.0}
    assert state.settled_round == 2972 and state.weeks["2972"]["settled"]["shares"] == {"bob": 1.0}
    earlier = validator.State(w.tmp / "earlier.json")   # a state that reads from before the first week: an old one
    earlier.receipts_upto = 0
    step(w, WEEK_BLOCKS + 200, eng, earlier, opening)
    assert list(earlier.weeks) == ["2972"] and list(packs(earlier, 2972)) == [f"{WEEK_BLOCKS + 100}-0"]
    assert earlier.receipts_upto >= WEEK_BLOCKS + 100                  # alice's receipt was read, and ignored


def test_a_contract_of_another_version_is_refused_cleanly(world, capsys):
    w = world
    for version in ("contract-v1.2", "contract-v1.4", "weekly"):
        path = w.tmp / f"{version}.json"
        path.write_text(json.dumps({**dataclasses.asdict(WEEKLY), "version": version}), encoding="utf-8")
        with pytest.raises(ValueError, match=f"is {version}, and this release of the code runs contract-v1.3"):
            contracts.load(path)
        with pytest.raises(SystemExit):
            miner.main(["status", "--contract", str(path), "--fake-chain", str(w.chain)])
        assert "the contract cannot be used" in capsys.readouterr().err
        with pytest.raises(SystemExit):
            validator.main(["--contract", str(path), "--benchmark", str(w.manifest), "--fake-chain", str(w.chain),
                            "--echo-engine", "--once", "--state-dir", str(w.tmp / "state")])
        assert "the contract cannot be used" in capsys.readouterr().err
    (w.tmp / "none.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="not a contract file"):
        contracts.load(w.tmp / "none.json")


def test_a_subnet_id_or_a_network_alone_never_leaves_the_contracts_subnet(world, monkeypatch, capsys):
    assert contracts.subnet(WEEKLY, None, None) == ("test", 661) == contracts.subnet(WEEKLY, 661, None)
    assert contracts.subnet(WEEKLY, None, "test") == ("test", 661) and contracts.subnet(WEEKLY, 5, "finney") == ("finney", 5)
    earlier = contracts.load(contracts.V1_PATH)                       # names no subnet, on finney
    for contract, netuid, network in ((WEEKLY, 5, None), (WEEKLY, None, "finney"), (earlier, 661, None),
                                      (earlier, None, None), (earlier, None, "test")):
        with pytest.raises(ValueError, match="needs|are needed"):
            contracts.subnet(contract, netuid, network)
    assert contracts.subnet(earlier, 661, "test") == ("test", 661)
    monkeypatch.setattr(miner.chains, "BittensorChain", lambda *a, **k: pytest.fail("a chain was opened"))
    monkeypatch.setattr(validator.chains, "BittensorChain", lambda *a, **k: pytest.fail("a chain was opened"))
    for given in (["--netuid", "661", "--contract", str(contracts.V1_PATH)], ["--network", "finney"]):
        with pytest.raises(SystemExit):
            miner.main(["status", *given])
        with pytest.raises(SystemExit):
            validator.main([*given, "--benchmark", str(world.manifest), "--echo-engine", "--dry-run", "--once",
                            "--state-dir", str(world.tmp / "state")])
        err = capsys.readouterr().err
        assert err.count("as well") == 2 and "a chain was opened" not in err


# The pool on disk: read again when its manifest files change, with --past for the documents of weeks already drawn.

def write_whole(path: Path, lines: list) -> None:
    """Write a manifest whole, to a new file renamed into place, as the validator guide asks of a pool in use."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    new.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(new, path)


def invoice_of_line(line: str) -> str:
    entry = json.loads(line)
    return entry["parent_document_id"] or entry["document_id"]


def pool_on_disk(root: Path) -> list:
    """A pool as make_week_pool writes it, with 12 originals of each difficulty, of which the last 4 of each are held
    back: their manifest lines are returned, to be added later as a manifest file of their own."""
    manifest = make_week_pool(root, per_tier=12)
    lines = manifest.read_text(encoding="utf-8").splitlines()
    held = [line for line in lines if re.fullmatch(r"zz-t\d\d-(8|9|10|11)", json.loads(line)["document_id"])]
    write_whole(manifest, [line for line in lines if line not in held])
    return held


def move_to_past(root: Path, invoices: set, add: list = ()) -> None:
    """As a pool owner may between weeks: every manifest line of `invoices` moves from manifests/ to past/, and the
    lines `add` come in as a manifest file of their own."""
    for manifest in sorted((root / "manifests").glob("*.jsonl")):
        lines = manifest.read_text(encoding="utf-8").splitlines()
        out = [line for line in lines if invoice_of_line(line) in invoices]
        past = root / "past" / manifest.name
        write_whole(past, (past.read_text(encoding="utf-8").splitlines() if past.exists() else []) + out)
        write_whole(manifest, [line for line in lines if line not in out])
    if add:
        write_whole(root / "manifests" / "more.jsonl", list(add))


def patterns(root: Path) -> tuple:
    return [str(root / "manifests" / "*.jsonl")], [str(root / "past" / "*.jsonl")]


def invoices_of(pool, record: dict) -> set:
    return {weekly.invoice_of(pool.documents[i]) for i in record["exam"] + record["confirm"]}


def on_disk(w, root: Path):
    """The pool of `root` as the validator reads it with --benchmark and --past patterns, and a pass over it."""
    pool = validator.Pool(*patterns(root))
    pool.check(SMALL, 1)

    def run(block: int, pool=pool, state=None):
        return validator.week_step(at(w, block), w.hub, validator.echo_engine(pool), SMALL, 1, pool, state,
                                   w.tmp / "work")
    return pool, run


def test_a_pool_changed_on_disk_is_read_again_and_no_new_week_draws_what_left_it(world, now):
    w, root = world, world.tmp / "disk"
    held = pool_on_disk(root)
    (pool, run), state = on_disk(w, root), validator.State(w.tmp / "state.json")
    run(100, state=state)                                       # week 2971 is drawn
    drawn, before = invoices_of(pool, state.weeks["2971"]), list(pool.current)
    move_to_past(root, drawn, held)                             # between weeks, while the validator runs
    salt = validator.week_salt(at(w, WEEK_BLOCKS + 100), SMALL, 2972)
    stale = {weekly.invoice_of(d) for part in weekly.draw(SMALL, before, 1, 2972, salt) for d in part}
    assert stale & drawn                                        # read at start-up only, it would draw some again
    run(WEEK_BLOCKS + 100, state=state)                         # no restart
    record = state.weeks["2972"]
    assert not invoices_of(pool, record) & drawn and pool.problem is None
    current = benchmark.load_pool(sorted((root / "manifests").glob("*.jsonl")))
    drawn_now = weekly.draw(SMALL, current, 1, 2972, salt)      # the week is the pool's on disk now, as drawn anew
    assert [[d.id for d in part] for part in drawn_now] == [record["exam"], record["confirm"]]
    assert {weekly.invoice_of(d) for d in pool.past} == drawn


def test_a_week_keeps_its_documents_when_they_move_to_past_with_or_without_a_restart(world, now):
    w, root = world, world.tmp / "disk"
    held = pool_on_disk(root)
    (pool, run), state = on_disk(w, root), validator.State(w.tmp / "state.json")
    pay(w, "alice", "alice/a1", make_adapter(w.tmp / "a1", fill=1), 100)
    run(200, state=state)
    record = state.weeks["2971"]
    assert packs(state)["100-0"]["status"] == "scored"
    scored = (record["fingerprint"], packs(state)["100-0"]["score"])
    move_to_past(root, invoices_of(pool, record), held)         # mid-week
    pay(w, "bob", "bob/b1", make_adapter(w.tmp / "b1", fill=2), 300)
    run(400, state=state)                                       # the same process reads the pool again
    assert packs(state)["300-0"]["status"] == "scored"
    assert (record["fingerprint"], packs(state)["100-0"]["score"]) == scored   # nothing is scored again
    pay(w, "carol", "carol/c1", make_adapter(w.tmp / "c1", fill=3), 500)
    restarted, read_back = on_disk(w, root)[0], validator.State(w.tmp / "state.json")   # a restart
    run(600, pool=restarted, state=read_back)
    assert packs(read_back)["500-0"]["status"] == "scored"
    without_past = validator.Pool(patterns(root)[0])
    with pytest.raises(ValueError, match="no longer in the pool"):   # without --past the week could not be scored
        validator.week_documents(SMALL, 1, read_back.weeks["2971"], without_past.documents)


def test_a_pool_that_changed_but_cannot_be_used_draws_no_new_week_while_the_drawn_one_goes_on(world, now, caplog):
    w, root = world, world.tmp / "disk"
    held = pool_on_disk(root)
    (pool, run), state = on_disk(w, root), validator.State(w.tmp / "state.json")
    run(100, state=state)
    drawn = invoices_of(pool, state.weeks["2971"])
    lines = (root / "manifests" / "pool.jsonl").read_text(encoding="utf-8").splitlines()
    write_whole(root / "past" / "pool.jsonl", [line for line in lines if invoice_of_line(line) in drawn])  # half moved
    pay(w, "alice", "alice/a1", make_adapter(w.tmp / "a1", fill=1), 300)
    run(400, state=state)
    assert "both in the pool" in pool.problem and "cannot be used" in caplog.text
    assert packs(state)["300-0"]["status"] == "scored"         # the week already drawn goes on
    with pytest.raises(ValueError, match="week 2972 is not drawn"):
        run(WEEK_BLOCKS + 100, state=state)                     # no new week from the pool read before
    assert "2972" not in state.weeks
    write_whole(root / "manifests" / "pool.jsonl", [line for line in lines if invoice_of_line(line) not in drawn])
    write_whole(root / "manifests" / "more.jsonl", held)
    run(WEEK_BLOCKS + 200, state=state)                         # the move finished: the pool is taken
    assert pool.problem is None and not invoices_of(pool, state.weeks["2972"]) & drawn


def test_a_pool_that_cannot_be_used_is_read_again_at_each_pass_and_taken_once_it_can_be(world, now, caplog):
    w, root = world, world.tmp / "disk"
    held = pool_on_disk(root)
    (pool, run), state = on_disk(w, root), validator.State(w.tmp / "state.json")
    run(100, state=state)
    page = root / json.loads(held[0])["page_paths"][0]
    away = page.with_name(page.name + ".away")
    page.rename(away)
    write_whole(root / "manifests" / "more.jsonl", held)        # a manifest before a file it names
    run(200, state=state)
    run(300, state=state)
    assert "missing" in pool.problem and caplog.text.count("cannot be used") == 1   # said once, not at every pass
    away.rename(page)                                           # the file comes; no manifest file changes
    run(WEEK_BLOCKS + 100, state=state)
    assert pool.problem is None and "2972" in state.weeks
    assert {invoice_of_line(line) for line in held} <= {weekly.invoice_of(d) for d in pool.current}



def test_a_pool_read_again_that_cannot_fill_a_week_is_not_taken(world, now):
    w, root = world, world.tmp / "disk"
    pool_on_disk(root)
    (pool, run), state = on_disk(w, root), validator.State(w.tmp / "state.json")
    run(100, state=state)
    before = dict(pool.documents)
    manifest = next((root / "manifests").glob("*.jsonl"))
    lines = manifest.read_text(encoding="utf-8").splitlines()
    write_whole(manifest, [line for line in lines if re.fullmatch(r"zz-t01-[0-3]", json.loads(line)["document_id"])])
    run(200, state=state)                                       # every file is there, but no week can be drawn from it
    assert pool.problem and pool.problem.startswith("ValueError") and pool.documents == before
    with pytest.raises(ValueError, match="is not drawn"):
        run(WEEK_BLOCKS + 100, state=state)                     # and no new week is drawn from it
    assert "2972" not in state.weeks and pool.documents == before


def test_a_week_drawn_again_under_a_new_contract_waits_while_the_pool_cannot_be_used(world, now):
    w, root = world, world.tmp / "disk"
    manifest = make_week_pool(root, per_tier=12, captured=4)    # the documents read first could be drawn under either
    pool, state = validator.Pool(*patterns(root)), validator.State(w.tmp / "state.json")
    pool.check(SMALL, 1)

    def run(block: int, contract):
        return validator.week_step(at(w, block), w.hub, validator.echo_engine(pool), contract, 1, pool, state,
                                   w.tmp / "work")
    pay(w, "alice", "alice/a1", make_adapter(w.tmp / "a1", fill=1), 100)
    run(200, SMALL)                                             # drawn under a contract that draws originals only
    before = [state.weeks["2971"]["exam"], state.weeks["2971"]["confirm"]]
    lines = manifest.read_text(encoding="utf-8").splitlines()
    page = root / json.loads(lines[0])["page_paths"][0]
    page.rename(page.with_name(page.name + ".away"))
    write_whole(manifest, lines)                                # the pool on disk changed and cannot be used
    pay(w, "bob", "bob/b1", make_adapter(w.tmp / "b1", fill=2), 300)
    with pytest.raises(ValueError, match="is not drawn"):
        run(400, CAPTURED)                                      # the week no longer fits the contract
    assert [state.weeks["2971"]["exam"], state.weeks["2971"]["confirm"]] == before


def test_the_validator_takes_patterns_and_past_manifests_on_its_command_line(world, capsys):
    w, root = world, world.tmp / "disk"
    pool_on_disk(root)
    exam = w.tmp / "exam.json"
    exam.write_text(json.dumps(EXAM), encoding="utf-8")
    current, past = patterns(root)
    common = ["--netuid", "1", "--benchmark", *current, "--past", *past, "--fake-chain", str(w.chain), "--echo-engine",
              "--once"]
    weeks = [*common, "--exam-file", str(exam), "--contract", contract_file(w.tmp, first_week=2971, exam_documents=4)]
    at(w, 200)
    assert validator.main([*weeks, "--state-dir", str(w.tmp / "state")]) == 0
    lines = (root / "manifests" / "pool.jsonl").read_text(encoding="utf-8").splitlines()
    write_whole(root / "past" / "pool.jsonl", lines[:1])       # a document in both lists
    with pytest.raises(SystemExit):
        validator.main([*weeks, "--state-dir", str(w.tmp / "other")])
    assert "both in the pool" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        validator.main([*common, "--contract", str(contracts.V1_PATH), "--state-dir", str(w.tmp / "daily")])
    assert "--past is for the weekly contract" in capsys.readouterr().err
