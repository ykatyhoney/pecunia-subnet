"""Tests for drawing a round's documents from the pool."""
import json

import pytest

from pecunia.benchmark import Document, inspect_pool, load_pool, load_pools, sample


def doc(document_id, parent=None):
    return Document({"document_id": document_id, "parent_document_id": parent}, {}, [], [])


def test_every_capture_of_an_invoice_is_drawn_together():
    pool = [doc("a"), doc("a-scan", "a"), doc("a-scan-photo", "a-scan"),  # a photo of a scan
            doc("b-scan", "b"), doc("b-photo", "b"),                     # their original is not in the pool
            doc("c"), doc("d"), doc("x", "y"), doc("y", "x")]            # a cycle must not hang the draw
    lineages = [{"a", "a-scan", "a-scan-photo"}, {"b-scan", "b-photo"}, {"c"}, {"d"}]
    for seed in range(20):
        chosen = {d.id for d in sample(pool, 2, f"seed{seed}")}
        assert len(chosen) >= 2 and all(group <= chosen or not group & chosen for group in lineages)
    assert sample(pool, 3, "s") == sample(list(reversed(pool)), 3, "s")  # reproducible, whatever the order


def test_inspect_pool_names_missing_files_and_counts_documents_without_ocr(tmp_path):
    present = tmp_path / "page.png"
    present.write_bytes(b"x")
    ocr = tmp_path / "page.json"
    ocr.write_text("{}")
    missing = tmp_path / "gone.png"
    pool = [Document({"document_id": "a"}, {}, [missing], []),
            Document({"document_id": "b"}, {}, [present], [ocr])]
    gone, without = inspect_pool(pool)
    assert gone == [missing] and without == 1


def test_lineages_pass_through_documents_without_annotations(tmp_path):
    (tmp_path / "annotations").mkdir()
    (tmp_path / "manifests").mkdir()
    lines = []
    for doc_id, parent, annotated in (("o", None, True), ("a", "o", False), ("b", "a", True),  # b is a scan of a
                                      *((f"x{i:02}", None, True) for i in range(30))):
        if annotated:
            (tmp_path / "annotations" / f"{doc_id}.json").write_text("{}")
        lines.append(json.dumps({"document_id": doc_id, "parent_document_id": parent, "page_paths": [], "ocr_paths": [],
                                 "annotation_path": f"annotations/{doc_id}.json" if annotated else None}))
    (tmp_path / "manifests" / "m.jsonl").write_text("\n".join(lines) + "\n")
    pool = load_pool([tmp_path / "manifests" / "m.jsonl"])
    assert "a" not in {d.id for d in pool} and next(d.root for d in pool if d.id == "b") == "o"
    for seed in range(50):
        chosen = {d.id for d in sample(pool, 5, f"seed{seed}")}
        assert ("o" in chosen) == ("b" in chosen)


def test_past_documents_are_read_apart_with_lineages_across_both_and_gone_ones_skipped(tmp_path):
    def manifest(folder: str, *documents) -> list:
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / "annotations").mkdir(exist_ok=True)
        lines = []
        for doc_id, parent, kept in documents:
            if kept:
                (tmp_path / "annotations" / f"{doc_id}.json").write_text("{}")
            lines.append(json.dumps({"document_id": doc_id, "parent_document_id": parent, "page_paths": [],
                                     "ocr_paths": [], "annotation_path": f"annotations/{doc_id}.json"}))
        (tmp_path / folder / "m.jsonl").write_text("\n".join(lines) + "\n")
        return [tmp_path / folder / "m.jsonl"]

    current = manifest("manifests", ("a", None, True), ("x-photo", "x-scan", True))   # a photo of a scan...
    past = manifest("past", ("x-scan", "x", True), ("c", None, True), ("gone", None, False))  # ...in the past ones
    pool, kept = load_pools(current, past)
    assert [d.id for d in pool] == ["a", "x-photo"] and [d.id for d in kept] == ["c", "x-scan"]   # "gone" skipped
    assert next(d.root for d in pool if d.id == "x-photo") == "x"                   # lineage followed across both
    with pytest.raises(OSError):                                # in the pool itself a missing annotation is an error
        load_pools(manifest("broken", ("gone", None, False)))
    with pytest.raises(ValueError, match="both in the pool"):
        load_pools(current, manifest("again", ("a", None, True)))
