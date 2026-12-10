"""Tests for exam folders: building one from pools, verifying it, weights and the qualifier."""
import dataclasses
import json

import pytest

from pecunia import exam as exams
from tests.helpers import CONTRACT_V2, make_exam, make_exam_pools

C = dataclasses.replace(CONTRACT_V2, qualifier_documents=6)


def test_an_exam_is_built_and_loaded(tmp_path):
    folder = make_exam(tmp_path, 7, C)
    exam = exams.load(folder, 7, C)
    assert len(exam.documents) == 20 and exam.round == 7 and len(exam.digest) == 64
    assert sorted(set(exam.part.values())) == ["open", "sealed"]
    assert all(d.ocr and all(p.is_file() for p in (*d.pages, *d.ocr)) for d in exam.documents)
    assert exams.LocalExams(tmp_path).load(7, C).digest == exam.digest
    assert [d.id for d in exam.subset(exam.qualifier)] == exam.qualifier


def test_the_parts_carry_their_weights(tmp_path):
    exam = exams.load(make_exam(tmp_path, 7, C, copies=5, sealed=1), 7, C)  # 5 sealed documents, 20 open
    share = {name: sum(w for d, w in exam.weights.items() if exam.part[d] == name) for name in ("open", "sealed")}
    assert share == pytest.approx({"open": 0.4, "sealed": 0.6}) and sum(exam.weights.values()) == pytest.approx(1.0)
    sealed = next(d for d in exam.documents if exam.part[d.id] == "sealed").id
    assert exam.weights[sealed] == pytest.approx(0.6 / 5)


def test_an_exam_of_one_part_gives_it_everything(tmp_path):
    pools = make_exam_pools(tmp_path / "pools", sealed=0)
    exams.build(tmp_path / "3", 3, pools, C.qualifier_documents)
    exam = exams.load(tmp_path / "3", 3, C)
    assert set(exam.part.values()) == {"open"} and sum(exam.weights.values()) == pytest.approx(1.0)


def test_the_qualifier_is_drawn_from_both_parts_and_the_same_for_everyone(tmp_path):
    exam = exams.load(make_exam(tmp_path, 7, C), 7, C)
    assert 6 <= len(exam.qualifier) <= 8 and {exam.part[d] for d in exam.qualifier} == {"open", "sealed"}
    assert exams.pick(exam.documents, exam.part, 6, "qualifier:7") == exam.qualifier
    assert exams.pick(exam.documents, exam.part, 6, "another seed") != exam.qualifier
    assert len(exams.pick(exam.documents, exam.part, 1000, "s")) == 20  # never more than the exam holds


def test_the_qualifier_takes_whole_lineages(tmp_path):
    pools = make_exam_pools(tmp_path / "pools", copies=4, sealed=0)
    manifest = pools["open"][0]
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    for line in lines:  # make copies 1 to 3 of each invoice captures of copy 0
        stem, _, copy = line["document_id"].rpartition("-")
        line["parent_document_id"] = None if copy == "0" else f"{stem}-0"
    manifest.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    exams.build(tmp_path / "5", 5, pools, 6)
    exam = exams.load(tmp_path / "5", 5, C)
    roots = {d.id: d.root for d in exam.documents}
    chosen = set(exam.qualifier)
    assert chosen and all(d in chosen for d, root in roots.items() if root in {roots[q] for q in chosen})


def test_a_lineage_survives_a_parent_that_is_left_out(tmp_path):
    pools = make_exam_pools(tmp_path / "pools", copies=3, sealed=0)
    manifest = pools["open"][0]
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    for line in lines:  # copy 1 is a scan of copy 0 without annotations, copy 2 a photo of that scan
        stem, _, copy = line["document_id"].rpartition("-")
        line["parent_document_id"] = None if copy == "0" else f"{stem}-{int(copy) - 1}"
        line["annotation_path"] = None if copy == "1" else line["annotation_path"]
    manifest.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    exams.build(tmp_path / "5", 5, pools, 6)
    exam = exams.load(tmp_path / "5", 5, C)
    assert len(exam.documents) == 10                      # the scans are left out
    assert all(d.root == f"{d.id.rpartition('-')[0]}-0" for d in exam.documents)   # the photo is still its invoice's


def test_two_pools_cannot_use_one_path_for_two_files(tmp_path):
    first = make_exam_pools(tmp_path / "a", prefix="a-", copies=1, sealed=0)
    second = make_exam_pools(tmp_path / "b", prefix="b-", copies=1, sealed=1)
    manifest = second["sealed"][0]
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    clash = json.loads(first["open"][0].read_text(encoding="utf-8").splitlines()[0])["page_paths"][0]
    (tmp_path / "b" / clash).write_bytes(b"another page under the same name")
    lines[0]["page_paths"] = [clash]
    manifest.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    with pytest.raises(exams.ExamError, match="different file"):
        exams.build(tmp_path / "5", 5, {**first, **second}, 6)


def test_no_exam_is_not_an_error(tmp_path):
    with pytest.raises(exams.ExamNotReady):
        exams.load(tmp_path / "9", 9, C)


def break_exam(folder, **changes):
    index = json.loads((folder / "exam.json").read_text(encoding="utf-8"))
    index.update(changes)
    (folder / "exam.json").write_text(json.dumps(index), encoding="utf-8")
    return index


def test_a_changed_file_is_refused(tmp_path):
    folder = make_exam(tmp_path, 7, C)
    annotation = next((folder / "annotations").iterdir())
    annotation.write_text(annotation.read_text(encoding="utf-8").replace("EUR", "USD").replace("GBP", "EUR"))
    with pytest.raises(exams.ExamError, match="does not match its hash"):
        exams.load(folder, 7, C)


def test_a_missing_or_unlisted_file_is_refused(tmp_path):
    folder = make_exam(tmp_path, 7, C)
    index = json.loads((folder / "exam.json").read_text(encoding="utf-8"))
    page = next(name for name in index["files"] if name.startswith("pages/"))
    files = dict(index["files"])
    del files[page]
    break_exam(folder, files=files)
    with pytest.raises(exams.ExamError, match="not in the file list"):
        exams.load(folder, 7, C)
    break_exam(folder, files=index["files"])
    (folder / page).unlink()
    with pytest.raises(exams.ExamError, match="missing"):
        exams.load(folder, 7, C)


@pytest.mark.parametrize("changes, problem", [
    ({"round": 8}, "exam of round 8"),
    ({"exam": "exam-v0"}, "this code reads exam-v1"),
    ({"parts": {}}, "wrong form"),
    ({"qualifier": ["no-such-document", "nor-this"]}, "not in the exam"),
    ({"files": {"../outside.json": "0" * 64}}, "leaves the exam folder"),
    ({"files": {"/etc/hostname": "0" * 64}}, "not a relative path"),
])
def test_a_broken_index_is_refused(tmp_path, changes, problem):
    folder = make_exam(tmp_path, 7, C)
    break_exam(folder, **changes)
    with pytest.raises(exams.ExamError, match=problem):
        exams.load(folder, 7, C)


def test_a_part_the_contract_does_not_weigh_is_refused(tmp_path):
    folder = make_exam(tmp_path, 7, C)
    with pytest.raises(exams.ExamError, match="gives no weight"):
        exams.load(folder, 7, dataclasses.replace(C, part_weights={"open": 1.0}))


def test_without_a_qualifier_every_document_is_one(tmp_path):
    folder = make_exam(tmp_path, 7, C)
    break_exam(folder, qualifier=[])
    assert len(exams.load(folder, 7, C).qualifier) == 20


def test_an_exam_is_not_built_over_another(tmp_path):
    make_exam(tmp_path, 7, C)
    with pytest.raises(exams.ExamError, match="not empty"):
        exams.build(tmp_path / "7", 7, make_exam_pools(tmp_path / "again"), 6)


def test_the_packing_script_builds_an_exam_a_validator_can_load(tmp_path, capsys):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_exam.py"
    spec = importlib.util.spec_from_file_location("make_exam", path)
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    pools = make_exam_pools(tmp_path / "pools")
    args = ["--round", "20778", "--out", str(tmp_path / "exams" / "20778"),
            "--part", f"open={pools['open'][0]}", "--part", f"sealed={pools['sealed'][0]}"]
    assert make.main(args) == 0
    out = capsys.readouterr().out
    assert "round 20778, 20 documents {'open': 10, 'sealed': 10}" in out and "the exam opens" in out
    exam = exams.load(tmp_path / "exams" / "20778", 20778, CONTRACT_V2)
    assert len(exam.documents) == 20 and exams.load(tmp_path / "exams" / "20778", None, CONTRACT_V2).round == 20778
    with pytest.raises(SystemExit):   # never over an existing exam
        make.main(args)
    with pytest.raises(SystemExit):   # a part the contract does not weigh
        make.main(["--round", "5", "--out", str(tmp_path / "x"), "--part", f"bonus={pools['open'][0]}"])
    with pytest.raises(SystemExit):   # contract-v1 has no exams
        make.main([*args[:3], str(tmp_path / "y"), *args[4:], "--contract", str(path.parents[1] / "contract.json")])


def rewrite_manifest(folder, change):
    """Apply change(entry) to the first entry of the open part's manifest and fix the manifest's hash in exam.json."""
    from pecunia.adapter import sha256_file
    manifest = folder / "manifests" / "open.jsonl"
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    change(lines[0])
    manifest.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    index = json.loads((folder / "exam.json").read_text(encoding="utf-8"))
    index["files"]["manifests/open.jsonl"] = sha256_file(manifest)
    (folder / "exam.json").write_text(json.dumps(index), encoding="utf-8")


@pytest.mark.parametrize("field, value", [
    ("annotation_path", "../../outside.json"), ("annotation_path", "/etc/hostname"),
    ("page_paths", ["../outside.png"]), ("ocr_paths", ["/etc/hostname"]), ("page_paths", [7]),
])
def test_a_manifest_cannot_point_outside_the_file_list(tmp_path, field, value):
    folder = make_exam(tmp_path, 7, C)
    (tmp_path / "outside.json").write_text("{}")
    rewrite_manifest(folder, lambda entry: entry.update({field: value}))
    with pytest.raises(exams.ExamError, match="not in the file list"):
        exams.load(folder, 7, C)


@pytest.mark.parametrize("index", [
    "[" * 100_000, '{"exam": "exam-v1", "round": 7, "parts": {"open": [["x"]]}, "files": {}, "qualifier": []}',
    '{"exam": "exam-v1", "round": 7, "parts": {"open": ["m"]}, "files": {"a\\u0000b": "0"}, "qualifier": []}',
    '{"exam": "exam-v1", "round": 7, "parts": {"open": ["m"]}, "files": {"' + "k" * 5000 + '": "0"}}',
    '{"exam": "exam-v1", "round": 7, "parts": {"open": ["m"]}, "files": {"m": 5}}', "null", "7",
])
def test_whatever_is_wrong_with_an_exam_is_an_exam_error(tmp_path, index):
    folder = make_exam(tmp_path, 7, C)
    (folder / "exam.json").write_text(index, encoding="utf-8")
    with pytest.raises(exams.ExamError):
        exams.load(folder, 7, C)


def test_a_broken_manifest_or_qualifier_is_an_exam_error(tmp_path):
    folder = make_exam(tmp_path, 7, C)
    break_exam(folder, qualifier=[["a list"], 7])
    with pytest.raises(exams.ExamError):
        exams.load(folder, 7, C)
    folder = make_exam(tmp_path / "again", 7, C)
    rewrite_manifest(folder, lambda entry: entry.update(document_id=["not", "text"]))
    with pytest.raises(exams.ExamError):
        exams.load(folder, 7, C)


def test_an_exam_never_carries_a_source_record_id(tmp_path):
    pools = make_exam_pools(tmp_path / "pools", sealed=1)
    for manifests in pools.values():
        for manifest in manifests:
            lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
            for line in lines:
                line["source_record_id"] = f"pool-record-{line['document_id']}"
            manifest.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    exams.build(tmp_path / "7", 7, pools, 6)
    text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "7" / "manifests").glob("*.jsonl"))
    assert "pool-record-" not in text
    exam = exams.load(tmp_path / "7", 7, C)
    assert exam.documents and all(d.entry["source_record_id"] is None for d in exam.documents)
