"""The documents a validator evaluates: manifest entries, ground truth, page images and OCR output.

A benchmark pool follows the pecunia-datasets layout: manifests/*.jsonl with paths relative to the
pool root (two levels above each manifest unless a root is given).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

from . import workspace  # first: puts pecunia-datasets/tools on sys.path for qc, when it is there

if workspace.FOUND:  # validators: ground truth is read exactly as pecunia-datasets' qc.py reads it
    import qc
    load_annotation = qc.load_json
else:
    def load_annotation(path) -> dict:
        """Miners' own pools, without pecunia-datasets: a JSON file with every fractional number as a
        Decimal, so amounts stay exact."""
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_float=Decimal)


@dataclass(frozen=True)
class Document:
    entry: dict         # manifest-v1 entry
    gt: dict            # invoice-v1 ground truth, amounts as Decimal
    pages: list[Path]   # page images in page order
    ocr: list[Path]     # OCR output per page, same order; empty if the pool has none
    root: str = ""      # the original it descends from; empty: work it out from the documents at hand

    @property
    def id(self) -> str:
        return self.entry["document_id"]


def lineage_root(document_id: str, parents: dict) -> str:
    """The original a document descends from, following parents (a scan of a scan, say) as far as known."""
    seen = set()
    while parents.get(document_id) and document_id not in seen:
        seen.add(document_id)
        document_id = parents[document_id]
    return document_id


def _read(manifests, root, parents: dict, gone_ok: bool = False) -> list[Document]:
    """The annotated documents of the manifest files, in their order; every entry's parent goes into `parents`. With
    gone_ok, a document whose annotation file is gone is left out."""
    documents = []
    for manifest in map(Path, manifests):
        pool = Path(root) if root else manifest.resolve().parent.parent
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            parents[entry["document_id"]] = entry["parent_document_id"]  # unannotated documents still link lineages
            if not entry["annotation_path"] or (gone_ok and not (pool / entry["annotation_path"]).is_file()):
                continue
            documents.append(Document(
                entry=entry,
                gt=load_annotation(pool / entry["annotation_path"]),
                pages=[pool / p for p in entry["page_paths"]],
                ocr=[pool / p for p in entry["ocr_paths"]],
            ))
    return documents


def _rooted(documents: list[Document], parents: dict) -> list[Document]:
    """The documents with their lineage roots, sorted by document id; duplicate ids are refused."""
    documents = sorted((replace(d, root=lineage_root(d.id, parents)) for d in documents), key=lambda d: d.id)
    ids = [d.id for d in documents]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate document ids across the manifests")
    return documents


def load_pool(manifests, root=None) -> list[Document]:
    """Every annotated document in the given manifest files, sorted by document id."""
    parents: dict = {}
    return _rooted(_read(manifests, root, parents), parents)


def load_pools(manifests, past=(), root=None) -> tuple[list[Document], list[Document]]:
    """The documents of `manifests`, as load_pool gives them, and those of `past`, sorted by id: documents kept only
    to be looked up, of which any whose annotation file is gone is left out, since it can no longer be scored.
    Lineages are followed across both. A document in both is refused."""
    parents: dict = {}
    documents, kept = _read(manifests, root, parents), _read(past, root, parents, gone_ok=True)
    documents, kept = _rooted(documents, parents), _rooted(kept, parents)
    both = sorted({d.id for d in documents} & {d.id for d in kept})
    if both:
        raise ValueError(f"documents both in the pool and in its past documents: {len(both)}, for example {both[0]}")
    return documents, kept


def inspect_pool(documents: list[Document]) -> tuple[list[Path], int]:
    """Page and OCR paths that are missing, and how many documents have no OCR list at all."""
    missing = [path for document in documents for path in (*document.pages, *document.ocr) if not path.is_file()]
    without_ocr = sum(1 for document in documents if not document.ocr)
    return missing, without_ocr


def sample(documents: list[Document], size: int, seed: str) -> list[Document]:
    """A reproducible subset: the same documents and seed always give the same sample.

    Every variant of an invoice (its PDF, scan and photo) is drawn together, so a round compares
    each capture of the same invoice.
    """
    parents = {d.id: d.entry["parent_document_id"] for d in documents}
    groups: dict[str, list[Document]] = {}
    for d in documents:
        groups.setdefault(d.root or lineage_root(d.id, parents), []).append(d)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    chosen = []
    for key in order:
        if len(chosen) >= size:
            break
        chosen += groups[key]
    return sorted(chosen, key=lambda d: d.id)
