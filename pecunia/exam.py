"""An exam: the documents of one round under contract-v2.

An exam is a pool in the pecunia-datasets layout with a file list on top, one folder per round:

  <exams>/<round>/
    exam.json            {"exam": "exam-v1", "round": N,
                          "parts": {"open": ["manifests/open.jsonl"], "sealed": ["manifests/sealed.jsonl"]},
                          "qualifier": ["<document id>", ...],
                          "files": {"<path>": "<sha256>", ...}}
    manifests/  pages/  ocr/  annotations/

"parts" says which manifests make up each exam part; the contract's part_weights say how much each part
counts. "qualifier" is the subset every package runs first. "files" lists every manifest, page, OCR and
annotation file with its hash, so the exam is exactly what its exam.json says and nothing else is read.

This module reads and checks an exam folder and builds one from pools (scripts/make_exam.py). How the folder
gets onto a validator's disk (publication, the time lock on the sealed part) is outside it.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import benchmark
from .adapter import sha256_file

EXAM_VERSION = "exam-v1"
INDEX = "exam.json"
MAX_INDEX_BYTES = 64 << 20
PREFIX = "exam:"
COMMITMENT = re.compile(r"exam:(?P<round>[0-9]{1,10}):(?P<digest>[0-9a-f]{64})")


def commitment(round_index: int, digest: str) -> str:
    """The on-chain text by which the owner names a round's exam: its exam.json's sha256 (Exam.digest)."""
    return f"{PREFIX}{round_index}:{digest}"


def parse_commitment(text) -> tuple[int, str] | None:
    match = COMMITMENT.fullmatch(text.strip()) if isinstance(text, str) else None
    return (int(match["round"]), match["digest"]) if match else None


def anchor(commitments, neurons, owner_uid: int | None, round_index: int) -> str | None:
    """The digest of the round's exam as the owner's hotkey committed it, among `commitments` (the chain as it
    stood at the round's deadline), or None if it committed none for this round."""
    owner = next((n.hotkey for n in neurons if n.uid == owner_uid), None) if owner_uid is not None else None
    for c in commitments:
        named = parse_commitment(c.data) if c.hotkey == owner else None
        if named is not None and named[0] == round_index:
            return named[1]
    return None


class ExamNotReady(Exception):
    """There is no exam for the round on this machine yet."""


class ExamError(ValueError):
    """The exam folder is not a valid exam: the owner's problem or this machine's, never a miner's."""


@dataclass(frozen=True)
class Exam:
    round: int
    folder: Path
    documents: list                 # benchmark.Document, sorted by id
    part: dict                      # document id -> exam part
    weights: dict                   # document id -> share of the exam score; sums to 1
    qualifier: list                 # ids of the documents every package runs first, in id order
    digest: str                     # sha256 of exam.json: names this exam in reports

    def subset(self, ids) -> list:
        wanted = set(ids)
        return [d for d in self.documents if d.id in wanted]

    @property
    def entries(self) -> dict:
        return {d.id: d.entry for d in self.documents}


def _inside(folder: Path, relative: str) -> Path:
    """The path of a listed file, refusing anything that is absolute or leaves the exam folder."""
    if not isinstance(relative, str) or not relative or relative.startswith(("/", "\\")) or ":" in relative:
        raise ExamError(f"not a relative path: {str(relative)[:80]!r}")
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ExamError(f"{relative[:80]!r} leaves the exam folder")
    return path


def _listed(folder: Path, manifest: str, files: dict) -> None:
    """Refuse a manifest that names a page, OCR or annotation file outside the exam's file list. The list was
    checked file by file already, so after this nothing a manifest points at can lie outside the exam folder."""
    for number, line in enumerate(_inside(folder, manifest).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        if not isinstance(entry, dict):
            raise ExamError(f"{manifest} line {number} is not a manifest entry")
        paths = [*(entry.get("page_paths") or []), *(entry.get("ocr_paths") or [])]
        if entry.get("annotation_path"):
            paths.append(entry["annotation_path"])
        if not all(isinstance(p, str) and p in files for p in paths):
            raise ExamError(f"{manifest} line {number} uses files that are not in the file list")


def document_weights(part: dict, part_weights: dict) -> dict:
    """document id -> weight, so that each exam part present carries its share and the weights sum to 1."""
    counts: dict = {}
    for name in part.values():
        counts[name] = counts.get(name, 0) + 1
    unknown = sorted(set(counts) - set(part_weights))
    if unknown:
        raise ExamError(f"the exam has parts the contract gives no weight: {unknown}")
    total = sum(part_weights[name] for name in counts)
    return {document: part_weights[name] / total / counts[name] for document, name in part.items()}


def lineages(documents: list, part: dict) -> dict:
    """(exam part, lineage root) -> the ids of the captures of that invoice in the exam."""
    groups: dict = {}
    for d in documents:
        groups.setdefault((part[d.id], d.root or d.id), []).append(d.id)
    return groups


def pick(documents: list, part: dict, size: int, seed: str) -> list[str]:
    """About `size` document ids, drawn as whole lineages and in proportion to the exam parts.

    The draw depends only on the seed and the ids, so everyone who knows them draws the same documents. Whole
    lineages are taken because the worst-capture score of a document depends on its sibling captures.
    """
    groups = lineages(documents, part)
    order = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{key[0]}:{key[1]}".encode()).hexdigest())
    quota = {name: size * sum(1 for p in part.values() if p == name) / max(len(part), 1) for name in set(part.values())}
    taken: dict = dict.fromkeys(quota, 0)
    chosen = []
    for key in order:
        if taken[key[0]] < quota[key[0]]:
            chosen += groups[key]
            taken[key[0]] += len(groups[key])
    return sorted(chosen)


def load(folder: Path, round_index: int | None, contract) -> Exam:
    """Read and verify the exam in `folder`. Raises ExamNotReady without an exam.json, ExamError if it is broken.
    round_index None takes whichever round the folder says it is (a miner rehearsing on a past exam)."""
    folder = Path(folder)
    index = folder / INDEX
    if not index.is_file():
        raise ExamNotReady(f"no exam for round {round_index} in {folder}")
    if index.stat().st_size > MAX_INDEX_BYTES:
        raise ExamError(f"{index} is larger than {MAX_INDEX_BYTES} bytes")
    raw = index.read_bytes()
    try:
        data = json.loads(raw)
        if data["exam"] != EXAM_VERSION:
            raise ExamError(f"{index} is {str(data['exam'])[:40]!r}; this code reads {EXAM_VERSION}")
        if round_index is None and type(data["round"]) is int:
            round_index = data["round"]
        if data["round"] != round_index:
            raise ExamError(f"{index} is the exam of round {data['round']}, not {round_index}")
        parts, files, qualifier = data["parts"], data["files"], data.get("qualifier", [])
        if not (isinstance(parts, dict) and parts and isinstance(files, dict) and isinstance(qualifier, list)
                and all(isinstance(m, list) and m and all(isinstance(x, str) for x in m) for m in parts.values())
                and all(isinstance(k, str) and isinstance(v, str) for k, v in files.items())):
            raise ExamError(f"{index}: parts, files or qualifier have the wrong form")
        for relative, expected in files.items():
            path = _inside(folder, relative)
            if not path.is_file():
                raise ExamError(f"{relative[:80]} is listed in {INDEX} but missing")
            if sha256_file(path) != expected:
                raise ExamError(f"{relative[:80]} does not match its hash in {INDEX}")
    except ExamError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ExamError(f"{index} cannot be read: {type(exc).__name__}: {str(exc)[:200]}") from None

    try:
        documents, part = [], {}
        for name, manifests in sorted(parts.items()):
            for manifest in manifests:
                if manifest not in files:
                    raise ExamError(f"manifest {str(manifest)[:80]!r} is not in the file list")
                _listed(folder, manifest, files)  # before any file a manifest names is opened
            pool = benchmark.load_pool([_inside(folder, m) for m in manifests], root=folder)
            for d in pool:
                if not isinstance(d.id, str) or d.id in part:
                    raise ExamError(f"document {str(d.id)[:80]!r} is in two exam parts, or its id is not text")
                part[d.id] = name
            documents += pool
        if not documents:
            raise ExamError(f"{index} names no annotated documents")
        documents.sort(key=lambda d: d.id)
        if not all(isinstance(q, str) and q in part for q in qualifier):
            raise ExamError("the qualifier names documents that are not in the exam")
        # Without a usable qualifier every document is one, and no package is stopped early.
        qualifier = sorted(set(qualifier)) if len(set(qualifier)) >= 2 else sorted(part)
        return Exam(round_index, folder, documents, part, document_weights(part, contract.part_weights), qualifier,
                    hashlib.sha256(raw).hexdigest())
    except ExamError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ExamError(f"{index} cannot be loaded: {type(exc).__name__}: {str(exc)[:200]}") from None


def build(out: Path, round_index: int, parts: dict, qualifier_documents: int, seed: str | None = None) -> Path:
    """Write an exam folder at `out` from pools: parts maps an exam part to manifest files of the pecunia-datasets
    layout. Every annotated document and the files it uses are copied; documents without annotations are left out.
    Returns the path of exam.json."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ExamError(f"{out} is not empty")
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    listed, documents, part, index_parts = {}, [], {}, {}
    for name, manifests in sorted(parts.items()):
        lines = []
        for manifest in map(Path, manifests):
            root = manifest.resolve().parent.parent
            pool = benchmark.load_pool([manifest])
            packed = {d.id for d in pool}
            for d in pool:
                if d.id in part:
                    raise ExamError(f"document {d.id} appears twice")
                for relative in (*d.entry["page_paths"], *d.entry["ocr_paths"], d.entry["annotation_path"]):
                    target = _inside(out, relative)
                    if relative not in listed:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(root / relative, target)
                        listed[relative] = sha256_file(target)
                    elif sha256_file(root / relative) != listed[relative]:  # two pools use one path for two files
                        raise ExamError(f"{relative} is a different file in two of the pools")
                # A pool's internal source record id stays in the pool: exams never carry it.
                entry = {**d.entry, "source_record_id": None}
                if d.root != d.id and entry["parent_document_id"] not in packed:
                    # Its parent is left out (it has no annotations), and the lineage would end there: name the
                    # original instead, so the captures of one invoice are still one lineage in the exam.
                    entry = {**entry, "parent_document_id": d.root}
                lines.append(json.dumps(entry, ensure_ascii=False))
                part[d.id] = name
                documents.append(d)
        if not lines:
            raise ExamError(f"part {name} has no annotated documents")
        relative = f"manifests/{name}.jsonl"
        (out / relative).write_text("\n".join(lines) + "\n", encoding="utf-8")
        listed[relative] = sha256_file(out / relative)
        index_parts[name] = [relative]
    qualifier = pick(documents, part, qualifier_documents, seed or f"qualifier:{round_index}")
    index = {"exam": EXAM_VERSION, "round": round_index, "parts": index_parts, "qualifier": qualifier,
             "files": dict(sorted(listed.items()))}
    (out / INDEX).write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out / INDEX


class LocalExams:
    """Exams in a folder, one sub-folder per round: where a validator reads them from."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def load(self, round_index: int, contract) -> Exam:
        return load(self.root / str(round_index), round_index, contract)
