"""Score model outputs against invoice-v1 ground truth (score-v1).

The rules are in docs/scoring-specification.md; this is the reference implementation that
validators run and that miners can run on public dev data.

  python -m pecunia.scoring --manifest <pool>/manifests/<name>.jsonl --predictions <dir>
                          [--latency latency.json] [--out report.json] [--per-document]

Each prediction is the model's raw output for one document, saved as <dir>/<document_id>.json.
It is scored as text, so output that is not valid JSON still counts and scores zero. Ground
truth, known exceptions and slice metadata come from the manifest, whose paths resolve against
the pool root: two levels above the manifest unless --root is given, as in qc.py. --latency is
a JSON object mapping document_id to inference seconds; without it, speed is left out and the
other weights are scaled up.

Per-document results (--per-document) are for internal analysis only. Never publish them or
anything else that reveals individual hidden documents (docs/scoring-specification.md §11).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from . import workspace  # first: puts pecunia-datasets/tools on sys.path for qc

workspace.require()
import qc  # noqa: E402

try:  # optional: the same distance, computed in C
    from rapidfuzz.distance import Levenshtein as _rapidfuzz
except ImportError:
    _rapidfuzz = None

log = logging.getLogger(__name__)

SCORER_VERSION = "score-v1"
WEIGHTS = {"line_items": 0.30, "header": 0.20, "vat": 0.15, "math": 0.15, "generalization": 0.10,
           "json": 0.05, "speed": 0.05}
DOCUMENT_CATEGORIES = ("line_items", "header", "vat", "math", "json")

# Field path -> (comparison, weight within its category).
HEADER_FIELDS = {
    "document_type": ("enum", 1),
    "invoice_number": ("id", 2),
    "invoice_date": ("date", 2),
    "due_date": ("date", 1),
    "currency": ("code", 1),
    "purchase_order_number": ("id", 1),
    "payment_terms": ("text", 1),
    "supplier.name": ("text", 2),
    "supplier.address": ("text", 1),
    "supplier.country": ("code", 1),
    "customer.name": ("text", 2),
    "customer.address": ("text", 1),
    "customer.country": ("code", 1),
    "subtotal": ("amount", 2),
    "discount_total": ("amount", 1),
    "shipping_and_fees": ("amount", 1),
    "grand_total": ("amount", 3),
    "amount_paid": ("amount", 1),
    "amount_due": ("amount", 2),
}
VAT_FIELDS = {
    "prices_include_tax": ("bool", 1),
    "supplier.tax_id": ("tax_id", 2),
    "customer.tax_id": ("tax_id", 1),
    "tax_total": ("amount", 3),
}
TAX_BREAKDOWN_WEIGHT = 3
# Fields of list entries; within an entry every field weighs the same.
LINE_FIELDS = {"description": "text", "quantity": "number", "unit": "text", "unit_price": "amount",
               "net_amount": "amount", "tax_rate": "number", "tax_amount": "amount", "total": "amount"}
TAX_LINE_FIELDS = {"tax_type": "code", "rate": "number", "taxable_amount": "amount", "tax_amount": "amount"}
AMOUNT_KEYS = ("subtotal", "discount_total", "shipping_and_fees", "tax_total", "grand_total", "amount_paid", "amount_due")

ANLS_THRESHOLD = 0.5
MAX_OUTPUT_CHARS = 1_000_000
MAX_LIST_ENTRIES = 500  # predicted entries beyond this still count against the score but are never matched
SPEED_TARGET_S_PER_PAGE = 4.0  # full speed score at or below this
SPEED_LIMIT_S_PER_PAGE = 20.0  # zero at or above this
MIN_SLICE_DOCUMENTS = 10

INVOICE_SCHEMA = qc.validator("invoice-v1.schema.json")
SCHEMA_VERSION = INVOICE_SCHEMA.schema["properties"]["schema_version"]["const"]
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# What a numeric string may look like, written so that each character can be matched only one way.
NUMBER_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
TAX_ID_NOISE = re.compile(r"[\s.\-/]")


def to_decimal(x) -> Decimal | None:
    """A finite number from a JSON number or a numeric string; None for anything else."""
    if isinstance(x, bool):
        return None
    if isinstance(x, str):
        x = x.strip()
        if not NUMBER_TEXT.fullmatch(x):  # Decimal() also takes "2_3_1.78" and digits of other scripts: not numbers here
            return None
    elif isinstance(x, float):
        x = repr(x)
    elif not isinstance(x, (int, Decimal)):
        return None
    try:
        d = Decimal(x)
        return d if d.is_finite() and abs(d) < 10 ** 15 else None
    except ArithmeticError:  # not a number, or one like 1e1000000 that decimal arithmetic refuses
        return None


def blank(x) -> bool:
    return x is None or (isinstance(x, str) and not x.strip())


def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def normalize_text(s: str) -> str:
    return " ".join(nfkc(s).casefold().split())


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def levenshtein(a: str, b: str) -> int:
    return _rapidfuzz.distance(a, b) if _rapidfuzz else _levenshtein(a, b)


@lru_cache(maxsize=1 << 16)
def anls(gt: str, pred: str) -> float:
    """Normalised Levenshtein similarity of the normalised texts, zero below the ANLS threshold."""
    a, b = normalize_text(gt), normalize_text(pred)
    if not a and not b:
        return 1.0
    distance = levenshtein(a, b) / max(len(a), len(b))
    return 1 - distance if distance < ANLS_THRESHOLD else 0.0


def compare(kind: str, gt, pred, quantum: Decimal) -> float | None:
    """Score one predicted value: None when both sides are null, otherwise 0 to 1."""
    if blank(pred):
        pred = None
    if gt is None and pred is None:
        return None
    if gt is None or pred is None:
        return 0.0
    if kind in ("amount", "number"):
        value, expected = to_decimal(pred), Decimal(gt)
        if value is None:
            return 0.0
        if kind == "amount":
            value, expected = value.quantize(quantum, ROUND_HALF_UP), expected.quantize(quantum, ROUND_HALF_UP)
        return float(value == expected)
    if kind == "bool":
        if isinstance(pred, str):
            pred = {"true": True, "false": False}.get(pred.strip().lower())
        return float(pred is gt)
    if isinstance(pred, (bool, dict, list)):
        return 0.0
    pred = str(pred)
    if kind == "date":
        return float(pred.strip() == gt)
    if kind == "code":
        return float(nfkc(pred).strip().upper() == gt.upper())
    if kind == "enum":
        return float(pred.strip().lower() == gt)
    if kind == "id":
        return float("".join(nfkc(pred).split()).casefold() == "".join(nfkc(gt).split()).casefold())
    if kind == "tax_id":
        return float(TAX_ID_NOISE.sub("", nfkc(pred)).upper() == TAX_ID_NOISE.sub("", nfkc(gt)).upper())
    return anls(gt, pred)


def get_path(doc, path: str):
    for key in path.split("."):
        if not isinstance(doc, dict):
            return None
        doc = doc.get(key)
    return doc


def weighted_mean(parts) -> float | None:
    parts = [(score, weight) for score, weight in parts if score is not None]
    total = sum(weight for _, weight in parts)
    return sum(score * weight for score, weight in parts) / total if total else None


def mean_or_none(values) -> float | None:
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def best_assignment(scores: list[list[float]]) -> list[tuple[int, int]]:
    """(row, column) pairs with the largest total score, each row and column used at most once.

    Hungarian method with potentials, O(rows² × columns); rows <= columns after transposing.
    """
    if not scores or not scores[0]:
        return []
    if len(scores) > len(scores[0]):
        return sorted((i, j) for j, i in best_assignment([list(column) for column in zip(*scores)]))
    n, m = len(scores), len(scores[0])
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    owner, way = [0] * (m + 1), [0] * (m + 1)  # owner[j]: 1-based row holding column j
    for i in range(1, n + 1):
        owner[0], j0 = i, 0
        slack, used = [float("inf")] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = owner[j0], float("inf"), 0
            for j in range(1, m + 1):
                if not used[j]:
                    cost = -scores[i0 - 1][j - 1] - u[i0] - v[j]
                    if cost < slack[j]:
                        slack[j], way[j] = cost, j0
                    if slack[j] < delta:
                        delta, j1 = slack[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
    return sorted((owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j])


def pair_score(field_scores: dict) -> float:
    scores = [s for s in field_scores.values() if s is not None]
    return sum(scores) / len(scores) if scores else 1.0


def match_lists(gt_entries: list, pred_entries, fields: dict, quantum: Decimal):
    """Score a predicted list (line items, tax lines) against the ground truth.

    Entries are paired one-to-one to maximise the summed pair scores, regardless of order. The
    score is 2 × that sum / (ground-truth entries + predicted entries), so missing and extra
    entries both cost. Returns (score or None when both lists are empty, field scores of the pairs).
    """
    pred_entries = pred_entries if isinstance(pred_entries, list) else []
    if not gt_entries and not pred_entries:
        return None, []
    candidates = [p if isinstance(p, dict) else {} for p in pred_entries[:MAX_LIST_ENTRIES]]
    details = [[{f: compare(kind, g.get(f), p.get(f), quantum) for f, kind in fields.items()} for p in candidates]
               for g in gt_entries]
    pairs = [[pair_score(d) for d in row] for row in details]
    matched = best_assignment(pairs)
    total = sum(pairs[i][j] for i, j in matched)
    return 2 * total / (len(gt_entries) + len(pred_entries)), [details[i][j] for i, j in matched]


def strip_fence(body: str) -> tuple[str, bool]:
    """The body without a surrounding ``` or ```json code fence, and whether it had one.

    Done by slicing rather than with a regular expression, which can take hours on crafted whitespace.
    """
    if len(body) >= 6 and body.startswith("```") and body.endswith("```"):
        inner = body[3:-3]
        if inner[:4].lower() == "json":
            inner = inner[4:]
        return inner.strip(), True
    return body, False


def _not_json(name: str):
    raise ValueError(f"{name} is not JSON")


def parse_output(text) -> tuple[dict, float]:
    """The predicted object ({} when unreadable) and its JSON-validity score."""
    if not isinstance(text, str) or len(text) > MAX_OUTPUT_CHARS:
        return {}, 0.0
    body, fenced = strip_fence(text.strip())
    try:
        pred = json.loads(body, parse_float=Decimal, parse_constant=_not_json)  # NaN and Infinity are not JSON
    except (ValueError, RecursionError, ArithmeticError):  # ArithmeticError: an exponent Decimal cannot hold
        return {}, 0.0
    if not isinstance(pred, dict):
        return {}, 0.0
    return pred, 0.5 if fenced or qc.schema_errors(INVOICE_SCHEMA, pred) else 1.0


def for_checks(pred: dict, currency) -> dict:
    """The prediction in the shape qc.financial_checks expects: numbers as Decimal, anything unreadable as null."""
    def entries(key, fields):
        items = pred.get(key) if isinstance(pred.get(key), list) else []
        return [{f: to_decimal(e.get(f)) for f in fields} if isinstance(e, dict) else dict.fromkeys(fields)
                for e in items[:MAX_LIST_ENTRIES]]

    def iso(x):
        return x if isinstance(x, str) and ISO_DATE.fullmatch(x) else None

    include = pred.get("prices_include_tax")
    return {
        "currency": currency,
        "prices_include_tax": include if isinstance(include, bool) else None,
        "invoice_date": iso(pred.get("invoice_date")),
        "due_date": iso(pred.get("due_date")),
        "line_items": entries("line_items", ("quantity", "unit_price", "net_amount", "tax_rate", "tax_amount", "total")),
        "tax_breakdown": entries("tax_breakdown", ("rate", "taxable_amount", "tax_amount")),
        **{k: to_decimal(pred.get(k)) for k in AMOUNT_KEYS},
    }


def math_score(gt: dict, pred: dict, known_exceptions=()) -> float | None:
    """Share of the financial checks that hold on the ground truth and also hold on the prediction.

    Each check counts once; for per-line checks the prediction's pass count is divided by the
    larger of its own and the ground truth's number of instances, so leaving lines out does not help.
    """
    gt_runs, failing = Counter(), set(known_exceptions)
    for name, passed, _ in qc.financial_checks(gt):
        gt_runs[name] += 1
        if not passed:
            failing.add(name)
    holding = [name for name in gt_runs if name not in failing]
    if not holding:
        return None
    try:
        results = qc.financial_checks(for_checks(pred, gt["currency"]))
    except ArithmeticError:
        results = []
    runs, passes = Counter(), Counter()
    for name, passed, _ in results:
        runs[name] += 1
        passes[name] += passed
    return fmean(passes[name] / max(runs[name], gt_runs[name]) for name in holding)


def score_document(gt: dict, output, known_exceptions=()) -> dict:
    """Category scores (0 to 1, or None when not applicable) for one document's model output.

    `gt` is invoice-v1 ground truth loaded with qc.load_json, so amounts are Decimal.
    """
    pred, validity = parse_output(output)
    quantum = Decimal(1).scaleb(-qc.MINOR_UNIT_EXPONENT.get(gt["currency"] or "", 2))
    line_items, line_pairs = match_lists(gt["line_items"], pred.get("line_items"), LINE_FIELDS, quantum)
    tax_lines, _ = match_lists(gt["tax_breakdown"], pred.get("tax_breakdown"), TAX_LINE_FIELDS, quantum)

    def fields(spec):
        return [(compare(kind, get_path(gt, path), get_path(pred, path), quantum), weight)
                for path, (kind, weight) in spec.items()]

    result = {
        "line_items": line_items,
        "header": weighted_mean(fields(HEADER_FIELDS)),
        "vat": weighted_mean(fields(VAT_FIELDS) + [(tax_lines, TAX_BREAKDOWN_WEIGHT)]),
        "math": math_score(gt, pred, known_exceptions),
        "json": validity,
        "line_item_fields": {f: [p[f] for p in line_pairs if p[f] is not None] for f in LINE_FIELDS},
    }
    result["accuracy"] = weighted_mean([(result[c], WEIGHTS[c]) for c in DOCUMENT_CATEGORIES])
    return result


def capture(entry: dict) -> str:
    """'photo' or 'scan' for printed and re-captured documents (a 'photo:' or 'scan:' step), else 'augmented' or 'original'."""
    for kind in ("photo", "scan"):
        if any(op.startswith(f"{kind}:") for op in entry["augmentation"]):
            return kind
    return "augmented" if entry["origin"] == "augmented" else "original"


SLICES = {
    "language": lambda e: e["language"],
    "capture": capture,
    "difficulty": lambda e: e["difficulty"],
    "document_type": lambda e: e["document_type"],
    "pages": lambda e: "multi" if e["is_multi_page"] else "single",
}


def speed(seconds, pages: int) -> float:
    if seconds is None:
        return 0.0
    per_page = float(seconds) / max(pages, 1)
    return min(1.0, max(0.0, (SPEED_LIMIT_S_PER_PAGE - per_page) / (SPEED_LIMIT_S_PER_PAGE - SPEED_TARGET_S_PER_PAGE)))


def _file_hashes() -> dict:
    files = {"invoice-v1.schema.json": qc.SCHEMA_DIR / "invoice-v1.schema.json", "qc.py": Path(qc.__file__)}
    return {name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name, path in files.items()}


LOADED_HASHES = _file_hashes()  # taken when the schema and qc.py were loaded, which is what scores use until a restart


def contract_hashes() -> dict:
    """SHA-256 of the pecunia-datasets files score-v1 depends on, as this process loaded them (line endings
    normalised), so reports scored against different revisions can be told apart."""
    return dict(LOADED_HASHES)


def score_document_or_zero(gt: dict, output, known_exceptions=(), errors: list | None = None) -> dict:
    """score_document, or zero in every category if scoring the answer raises, as in score-v2.

    The exception is appended to errors when a list is given.
    """
    try:
        return score_document(gt, output, known_exceptions)
    except Exception as error:
        if errors is not None:
            errors.append(error)
        return {**dict.fromkeys((*DOCUMENT_CATEGORIES, "accuracy"), 0.0), "line_item_fields": {f: [] for f in LINE_FIELDS}}


def score_benchmark(documents: list, latency: dict | None = None, min_slice: int = MIN_SLICE_DOCUMENTS) -> dict:
    """Benchmark report for a list of (manifest entry, ground truth, model output)."""
    errors: list = []
    results = [score_document_or_zero(gt, output, entry["known_exceptions"], errors) for entry, gt, output in documents]
    if errors:  # when every document fails, look at the scorer rather than the answers
        log.log(logging.ERROR if len(errors) == len(results) else logging.WARNING,
                "score-v1: %d of %d documents could not be scored and count as 0 (first error: %.200r)",
                len(errors), len(results), errors[0])
    categories = {c: mean_or_none(r[c] for r in results) for c in DOCUMENT_CATEGORIES}

    # Generalization: per dimension, the mean over its slices of each slice's mean accuracy.
    slices, dimension_scores = {}, []
    for name, key in SLICES.items():
        groups = defaultdict(list)
        for (entry, _, _), r in zip(documents, results):
            groups[str(key(entry))].append(r["accuracy"])
        slices[name] = {value: {"documents": len(scores), "accuracy": fmean(scores)}
                        for value, scores in sorted(groups.items()) if len(scores) >= min_slice}
        if len(slices[name]) >= 2:
            dimension_scores.append(fmean(s["accuracy"] for s in slices[name].values()))
    categories["generalization"] = fmean(dimension_scores) if dimension_scores else mean_or_none(r["accuracy"] for r in results)
    # Speed counts only as far as the answer is right, so fast wrong answers earn nothing.
    categories["speed"] = None if latency is None else fmean(
        speed(latency.get(entry["document_id"]), entry["page_count"]) * r["accuracy"]
        for (entry, _, _), r in zip(documents, results))

    return {
        "scorer_version": SCORER_VERSION,
        "datasets_contract": contract_hashes(),
        "min_slice": min_slice,
        "documents": len(results),
        "final_score": weighted_mean((v, WEIGHTS[c]) for c, v in categories.items()),
        "categories": categories,
        "weights": WEIGHTS,
        "line_item_fields": {f: mean_or_none(s for r in results for s in r["line_item_fields"][f]) for f in LINE_FIELDS},
        "slices": slices,
        "per_document": [{"document_id": entry["document_id"], **{k: r[k] for k in (*DOCUMENT_CATEGORIES, "accuracy")}}
                         for (entry, _, _), r in zip(documents, results)],
    }


# ---------------------------------------------------------------------------------------------------------------
# score-v1.1 (contract-v1.2). Every comparison of score-v1, and a pack's score is the plain mean of its documents'
# scores. A document's score is the weighted mean of its score-v1 categories and its speed, which counts only as
# far as the answer is right. Generalization, which compares slices of a large benchmark, is not counted.
# ---------------------------------------------------------------------------------------------------------------

SCORER_V11 = "score-v1.1"


def document_score(result: dict, seconds, pages: int) -> float:
    """score-v1.1: one document's score, from its score_document result and the seconds its answer took."""
    parts = [(result[c], WEIGHTS[c]) for c in DOCUMENT_CATEGORIES]
    parts.append((speed(seconds, pages) * (result["accuracy"] or 0.0), WEIGHTS["speed"]))
    return weighted_mean(parts) or 0.0


def answer_digest(output) -> str | None:
    """A digest two answers share only if they say the same: of the object read from the answer, else of its text.
    None for an empty answer."""
    pred, _ = parse_output(output)
    if pred:
        text = json.dumps(pred, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    elif isinstance(output, str) and output.strip():
        text = output.strip()
    else:
        return None
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------------
# score-v2 (contract-v2, docs/rounds.md §4). It keeps every comparison rule of score-v1 and changes what is
# counted: straight-through (the whole document right) and the worst capture of an invoice are added, and the
# benchmark-level categories go. An exam's score is then a plain weighted mean of document scores, which the
# paired comparisons of weights-v2 rely on.
# ---------------------------------------------------------------------------------------------------------------

SCORER_V2 = "score-v2"
WEIGHTS_V2 = {"line_items": 0.25, "header": 0.15, "vat": 0.10, "straight_full": 0.20, "straight_core": 0.10,
              "worst_capture": 0.10, "math": 0.05, "json": 0.05}
BASE_CATEGORIES_V2 = ("line_items", "header", "vat", "math", "json", "straight_core", "straight_full")
# Straight-through, core: these must be exactly right (by their score-v1 comparison) or null on both sides...
CORE_EXACT = ("document_type", "invoice_number", "invoice_date", "due_date", "currency", "purchase_order_number",
              "supplier.tax_id", "customer.tax_id", "prices_include_tax", "subtotal", "discount_total",
              "shipping_and_fees", "tax_total", "grand_total", "amount_paid", "amount_due")
CORE_NAMES = ("supplier.name", "customer.name")  # ...and these close enough to be the same party
CORE_NAME_ANLS = 0.9
# Straight-through, full: every line's numbers exact and its description recognisably the same.
LINE_EXACT = ("quantity", "unit_price", "net_amount", "tax_rate", "tax_amount", "total")
LINE_DESCRIPTION_ANLS = 0.8
FIELD_KINDS = {path: kind for path, (kind, _) in {**HEADER_FIELDS, **VAT_FIELDS}.items()}


def _holds(score: float | None, threshold: float = 1.0) -> bool:
    """A field passes if it is null on both sides (not counted) or scores at least the threshold."""
    return score is None or score >= threshold - 1e-12


def straight_through(gt: dict, pred: dict, quantum: Decimal, tax_lines: float | None) -> tuple[float, float]:
    """(core, full), each 1.0 or 0.0: whether the prediction could be posted without a person correcting it.

    Core is the header: types, numbers, dates, tax ids and every amount exact, the party names at ANLS 0.9 or
    more, the tax breakdown matched entry for entry, and nothing where the document prints nothing. Full is core
    plus the line items: as many lines as the document has, each paired with one whose numbers are exact and
    whose description scores ANLS 0.8 or more.
    """
    def field(path: str, kind: str | None = None) -> float | None:
        return compare(kind or FIELD_KINDS[path], get_path(gt, path), get_path(pred, path), quantum)

    core = (all(_holds(field(path)) for path in CORE_EXACT)
            and all(_holds(field(path, "text"), CORE_NAME_ANLS) for path in CORE_NAMES)
            and _holds(tax_lines))
    if not core:
        return 0.0, 0.0
    expected, given = gt["line_items"], pred.get("line_items")
    given = given if isinstance(given, list) else []
    if len(given) != len(expected) or len(given) > MAX_LIST_ENTRIES:
        return 1.0, 0.0
    if not expected:
        return 1.0, 1.0
    lines = [p if isinstance(p, dict) else {} for p in given]

    def same(g: dict, p: dict) -> float:
        numbers = all(_holds(compare(LINE_FIELDS[f], g.get(f), p.get(f), quantum)) for f in LINE_EXACT)
        text = _holds(compare("text", g.get("description"), p.get("description"), quantum), LINE_DESCRIPTION_ANLS)
        return float(numbers and text)
    matrix = [[same(g, p) for p in lines] for g in expected]
    paired = sum(matrix[i][j] for i, j in best_assignment(matrix))
    return 1.0, float(paired >= len(expected) - 1e-9)


def score_document_v2(gt: dict, output, known_exceptions=()) -> dict:
    """The score-v2 categories of one document, without the worst-capture category (score_documents_v2 adds it).

    "base" is their weighted mean. An output that is not a JSON object is straight-through on nothing.
    """
    pred, validity = parse_output(output)
    quantum = Decimal(1).scaleb(-qc.MINOR_UNIT_EXPONENT.get(gt["currency"] or "", 2))
    line_items, _ = match_lists(gt["line_items"], pred.get("line_items"), LINE_FIELDS, quantum)
    tax_lines, _ = match_lists(gt["tax_breakdown"], pred.get("tax_breakdown"), TAX_LINE_FIELDS, quantum)

    def fields(spec):
        return [(compare(kind, get_path(gt, path), get_path(pred, path), quantum), weight)
                for path, (kind, weight) in spec.items()]

    core, full = straight_through(gt, pred, quantum, tax_lines) if validity > 0 else (0.0, 0.0)
    result = {
        "line_items": line_items,
        "header": weighted_mean(fields(HEADER_FIELDS)),
        "vat": weighted_mean(fields(VAT_FIELDS) + [(tax_lines, TAX_BREAKDOWN_WEIGHT)]),
        "math": math_score(gt, pred, known_exceptions),
        "json": validity,
        "straight_core": core,
        "straight_full": full,
    }
    result["base"] = weighted_mean([(result[c], WEIGHTS_V2[c]) for c in BASE_CATEGORIES_V2])
    return result


def score_documents_v2(items) -> dict[str, dict]:
    """document id -> its score-v2 categories and "score", for (document id, lineage root, ground truth, output,
    known exceptions) items.

    Captures of one invoice (the same lineage root: its PDF, a scan, a photo) also get the lowest base score among
    them as the worst-capture category, so reading the PDF and failing the photo is not half right. A document
    that is the only capture of its invoice among the items has no such category, and its other weights scale up.
    """
    results, groups = {}, defaultdict(list)
    for document_id, root, gt, output, known_exceptions in items:
        try:
            results[document_id] = score_document_v2(gt, output, known_exceptions)
        except Exception:  # whatever an answer does to the scorer costs that document, never the whole package
            results[document_id] = dict.fromkeys((*BASE_CATEGORIES_V2, "base"), 0.0)
        groups[root or document_id].append(document_id)
    for members in groups.values():
        worst = min(results[m]["base"] for m in members) if len(members) > 1 else None
        for m in members:
            results[m]["worst_capture"] = worst
            results[m]["score"] = weighted_mean([(results[m][c], w) for c, w in WEIGHTS_V2.items()])
    return results


def exam_mean(scores: dict, weights: dict) -> float | None:
    """The weighted mean of the document scores over the documents that have both a score and a weight."""
    shared = [d for d in scores if d in weights]
    total = sum(weights[d] for d in shared)
    return sum(scores[d] * weights[d] for d in shared) / total if total > 0 else None


def slices_v2(entries: dict, scores: dict, parts: dict | None = None) -> dict:
    """Mean document score per slice: {dimension: {value: {"documents", "score"}}}, for a report. `entries` maps
    document ids to manifest entries, `parts` to exam parts. Unlike score-v1, slices are only reported: the
    exam's make-up, not a category, is what balances languages, captures and tiers."""
    dimensions = dict(SLICES)
    if parts:
        dimensions["part"] = lambda e: parts.get(e["document_id"], "")
    report = {}
    for name, key in dimensions.items():
        groups = defaultdict(list)
        for document_id, entry in entries.items():
            if document_id in scores:
                try:
                    groups[str(key(entry))].append(scores[document_id])
                except KeyError:  # an entry without that field is in no slice of that dimension
                    continue
        report[name] = {value: {"documents": len(found), "score": fmean(found)} for value, found in sorted(groups.items())}
    return report


def load_documents(manifests, predictions: Path, root=None):
    """[(entry, ground truth, model output)] for every annotated manifest entry, and the ids with no prediction."""
    documents, missing = [], []
    for manifest in map(Path, manifests):
        pool = Path(root) if root else manifest.resolve().parent.parent
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if not entry["annotation_path"]:
                continue
            path = predictions / f"{entry['document_id']}.json"
            if path.is_file() and path.stat().st_size <= 4 * MAX_OUTPUT_CHARS:
                output = path.read_text(encoding="utf-8", errors="replace")
            else:
                output = ""
                missing.append(entry["document_id"])
            documents.append((entry, qc.load_json(pool / entry["annotation_path"]), output))
    return documents, missing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", nargs="+", required=True, help="manifest .jsonl file(s) of the documents to score")
    parser.add_argument("--predictions", required=True, help="folder with one <document_id>.json model output per document")
    parser.add_argument("--latency", help="JSON object: document_id -> inference seconds")
    parser.add_argument("--root", help="pool root for resolving manifest paths (default: two levels above each manifest)")
    parser.add_argument("--out", help="write the full report as JSON here")
    parser.add_argument("--per-document", action="store_true", help="include per-document scores in the report (internal use only)")
    parser.add_argument("--min-slice", type=int, default=MIN_SLICE_DOCUMENTS, help="smallest slice reported and used for generalization")
    args = parser.parse_args(argv)

    documents, missing = load_documents(args.manifest, Path(args.predictions), args.root)
    if not documents:
        sys.exit("no annotated documents in the manifest(s)")
    latency = json.loads(Path(args.latency).read_text(encoding="utf-8")) if args.latency else None
    report = score_benchmark(documents, latency, args.min_slice)
    report["missing_predictions"] = len(missing)
    if not args.per_document:
        del report["per_document"]

    c = report["categories"]
    print(f"{SCORER_VERSION}: {report['documents']} documents, final score {report['final_score']:.4f}"
          + ("" if latency else " (speed not measured)"))
    print("  " + "  ".join(f"{k} {'n/a' if v is None else f'{v:.4f}'}" for k, v in c.items()))
    print("  line-item fields: " + "  ".join(f"{k} {'n/a' if v is None else f'{v:.3f}'}"
                                             for k, v in report["line_item_fields"].items()))
    if missing:
        print(f"  {len(missing)} documents had no prediction and scored zero")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
