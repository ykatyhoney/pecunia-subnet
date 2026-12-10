"""Tests for score.py. Run from the repo root: python -m pytest tests"""
import copy
import itertools
import json
import logging
import random
import re
import time
from decimal import Decimal

import pytest

from pecunia import scoring as score

GT_PATH = score.qc.SCHEMA_DIR / "examples" / "de_invoice_two_vat_rates.json"
GT = score.qc.load_json(GT_PATH)
PLAIN = json.loads(GT_PATH.read_text(encoding="utf-8"))  # plain floats, for building model outputs


def run(pred) -> dict:
    output = pred if isinstance(pred, str) else json.dumps(pred, ensure_ascii=False)
    return score.score_document(GT, output)


def changed(**updates) -> dict:
    pred = copy.deepcopy(PLAIN)
    pred.update(updates)
    return pred


def test_perfect_output_scores_one():
    r = run(PLAIN)
    for category in score.DOCUMENT_CATEGORIES:
        assert r[category] == 1.0, category
    assert r["accuracy"] == 1.0


def test_code_fence_halves_json_validity_only():
    r = run("```json\n" + json.dumps(PLAIN) + "\n```")
    assert r["json"] == 0.5
    assert r["header"] == r["line_items"] == r["vat"] == r["math"] == 1.0


@pytest.mark.parametrize("text, expected", [
    ("```json\n{}\n```", ("{}", True)), ("```JSON{}```", ("{}", True)), ("```\n{}\n```", ("{}", True)),
    ("{}", ("{}", False)), ("```{}", ("```{}", False)),
])
def test_code_fences_are_stripped(text, expected):
    assert score.strip_fence(text) == expected


def test_fence_handling_takes_linear_time():
    started = time.perf_counter()
    for text in ("```" + " " * 300_000 + "x", "```json" + "\n" * 300_000 + "``", "```" + " \t" * 150_000 + "```x"):
        assert score.parse_output(text) == ({}, 0.0)
    assert score.parse_output("```json" + " " * 300_000 + "{}" + " " * 300_000 + "```")[1] == 0.5
    assert time.perf_counter() - started < 2.0


def test_unreadable_output_scores_zero():
    r = run("Sorry, I cannot read this invoice.")
    assert r["json"] == r["header"] == r["line_items"] == r["vat"] == r["math"] == 0.0


def test_missing_and_extra_lines_both_cost():
    n = len(PLAIN["line_items"])
    assert run(changed(line_items=PLAIN["line_items"][:-1]))["line_items"] == pytest.approx(2 * (n - 1) / (2 * n - 1))
    junk = dict(dict.fromkeys(score.LINE_FIELDS), description="Versandkosten")
    assert run(changed(line_items=PLAIN["line_items"] + [junk]))["line_items"] == pytest.approx(2 * n / (2 * n + 1))


def test_line_order_does_not_matter():
    assert run(changed(line_items=PLAIN["line_items"][::-1]))["line_items"] == 1.0


def test_wrong_grand_total_costs_header_and_math():
    r = run(changed(grand_total=PLAIN["grand_total"] + 1))
    assert r["header"] < 1 and r["math"] < 1
    assert r["line_items"] == r["vat"] == r["json"] == 1.0


def test_amounts_compare_to_the_cent():
    assert run(changed(grand_total=231.7800001))["header"] == 1.0
    r = run(changed(grand_total="231.78"))  # a numeric string still reads, but breaks the schema
    assert r["header"] == 1.0 and r["json"] == 0.5


def test_sign_matters():
    assert run(changed(grand_total=-PLAIN["grand_total"]))["header"] < 1


def test_values_not_printed_must_stay_null():
    r = run(changed(amount_due=PLAIN["grand_total"]))  # this invoice prints no separate amount due
    assert r["header"] < 1
    assert r["math"] == 1.0  # the ground truth has no amount_due check, so the prediction's is not counted


def test_text_gets_partial_credit():
    r = run(changed(supplier=dict(PLAIN["supplier"], name="Burobedarf Müller GmbH")))  # one character wrong
    assert 0.95 < r["header"] < 1


def test_tax_id_ignores_spacing():
    assert run(changed(supplier=dict(PLAIN["supplier"], tax_id="DE 123 456 789")))["vat"] == 1.0


def test_all_null_output_earns_only_validity():
    empty = dict.fromkeys(PLAIN)
    empty.update(schema_version="invoice-v1", document_type="invoice", line_items=[], tax_breakdown=[],
                 supplier=dict.fromkeys(PLAIN["supplier"]), customer=dict.fromkeys(PLAIN["customer"]))
    r = run(empty)
    assert r["json"] == 1.0
    assert r["line_items"] == r["vat"] == r["math"] == 0.0
    assert r["header"] < 0.1  # only document_type is right


def brute_force(scores):
    n, m = len(scores), len(scores[0])
    if n > m:
        return brute_force([list(column) for column in zip(*scores)])
    return max(sum(scores[i][p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))


def test_best_assignment_is_optimal():
    rng = random.Random(7)
    for _ in range(300):
        n, m = rng.randint(1, 6), rng.randint(1, 6)
        scores = [[rng.choice([0, 0.5, 1]) if rng.random() < 0.5 else rng.random() for _ in range(m)] for _ in range(n)]
        pairs = score.best_assignment(scores)
        assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == len(pairs) == min(n, m)
        assert sum(scores[i][j] for i, j in pairs) == pytest.approx(brute_force(scores))


def test_python_levenshtein_matches_rapidfuzz():
    if score._rapidfuzz is None:
        pytest.skip("rapidfuzz not installed")
    rng = random.Random(3)
    for _ in range(500):
        a, b = ("".join(rng.choice("abcdé ") for _ in range(rng.randint(0, 12))) for _ in range(2))
        assert score._levenshtein(a, b) == score._rapidfuzz.distance(a, b)


def entry(i, language, augmentation=(), origin="synthetic"):
    return {"document_id": f"d{i}", "known_exceptions": [], "language": language, "augmentation": list(augmentation),
            "origin": origin, "difficulty": "easy", "document_type": "invoice", "is_multi_page": False, "page_count": 1}


def test_benchmark_report():
    perfect = json.dumps(PLAIN)
    documents = [(entry(0, "de"), GT, perfect), (entry(1, "fr"), GT, perfect),
                 (entry(2, "fr", ["print", "photo:top-down"], "augmented"), GT, "")]
    report = score.score_benchmark(documents, latency={"d0": 1.0, "d1": 30.0}, min_slice=1)
    assert report["categories"]["speed"] == pytest.approx(1 / 3)  # fast, too slow, no measurement
    assert report["slices"]["capture"] == {"original": {"documents": 2, "accuracy": 1.0},
                                           "photo": {"documents": 1, "accuracy": 0.0}}
    # language: de 1.0 and fr 0.5 -> 0.75; capture: 1.0 and 0.0 -> 0.5; the other dimensions have one slice
    assert report["categories"]["generalization"] == pytest.approx((0.75 + 0.5) / 2)
    assert 0 < report["final_score"] < 1
    assert report["min_slice"] == 1 and set(report["datasets_contract"]) == {"invoice-v1.schema.json", "qc.py"}


def test_capture_needs_an_explicit_step():
    assert score.capture({"augmentation": [], "origin": "synthetic"}) == "original"
    assert score.capture({"augmentation": ["template:scanner-pro"], "origin": "synthetic"}) == "original"
    assert score.capture({"augmentation": ["print", "scan:300dpi", "greyscale"], "origin": "augmented"}) == "scan"
    assert score.capture({"augmentation": ["print", "photo:oblique"], "origin": "augmented"}) == "photo"
    assert score.capture({"augmentation": ["rotate:3", "jpeg:40"], "origin": "augmented"}) == "augmented"


def test_fast_wrong_answers_earn_no_speed():
    documents = [(entry(i, "de"), GT, "{}") for i in range(3)]
    report = score.score_benchmark(documents, latency={f"d{i}": 0.5 for i in range(3)})
    assert report["categories"]["speed"] < 0.05
    assert report["final_score"] < 0.05


def test_a_scoring_error_costs_only_its_document(monkeypatch, caplog):
    checks = score.qc.financial_checks

    def fragile(invoice):  # a check that raises on one answer
        if invoice.get("invoice_date") == "2024-02-30":
            raise ValueError("day is out of range for month")
        return checks(invoice)
    monkeypatch.setattr(score.qc, "financial_checks", fragile)
    caplog.set_level(logging.WARNING, logger=score.__name__)
    failing = json.dumps(changed(invoice_date="2024-02-30"))
    report = score.score_benchmark([(entry(0, "de"), GT, json.dumps(PLAIN)), (entry(1, "de"), GT, failing)], min_slice=1)
    assert [d["accuracy"] for d in report["per_document"]] == [1.0, 0.0]
    assert report["categories"]["header"] == 0.5 and report["line_item_fields"]["quantity"] == 1.0
    logged = [r for r in caplog.records if r.name == score.__name__]
    assert [r.levelname for r in logged] == ["WARNING"] and "1 of 2 documents" in logged[0].getMessage()
    caplog.clear()
    score.score_benchmark([(entry(0, "de"), GT, failing)], min_slice=1)
    assert [r.levelname for r in caplog.records if r.name == score.__name__] == ["ERROR"]


def test_scorer_hashes_are_of_the_files_as_loaded(monkeypatch):
    first = score.contract_hashes()
    monkeypatch.setattr(score.Path, "read_bytes", lambda self: b"edited on disk")
    assert score.contract_hashes() == first


@pytest.mark.parametrize("output", [
    '{"grand_total": 1e1000000}', '{"grand_total": 1E+1000000000000000000}', '{"grand_total": -1e999999999}',
    '{"line_items": [{"quantity": 1e400, "unit_price": 1e-1000000}]}', '{"grand_total": "1e1000000"}',
    '{"tax_breakdown": [{"rate": 1e999999}], "subtotal": 9e999999}',
])
def test_a_number_too_large_to_handle_costs_points_not_a_crash(output):
    r = run(output)
    assert r["header"] < 0.2 and r["json"] in (0.0, 0.5)
    assert score.score_document_v2(GT, output)["base"] < 0.2


def test_only_plain_numbers_read_as_numbers():
    for text in ("2_3_1.78", "٢٣١.٧٨", "２３１.７８", "231,78", "0x1F", "Infinity", "nan"):
        assert score.to_decimal(text) is None, text       # Decimal() would take the first three
    for text, value in (("231.78", "231.78"), (" 231.78 ", "231.78"), ("-5", "-5"), ("+.5", "0.5"), ("5.", "5"),
                        ("1e3", "1000"), ("12E-1", "1.2")):
        assert score.to_decimal(text) == Decimal(value), text
    assert run(changed(grand_total="2_3_1.78"))["header"] < 1.0


def test_long_strings_that_are_not_numbers_are_refused_quickly():
    started = time.perf_counter()
    for text in ("1" * 8000 + "x", "1" * 4000 + "e" + "1" * 4000 + "x", "-" + "9" * 8000 + ".x", "1" * 8000 + "e"):
        assert score.to_decimal(text) is None
    answer = json.dumps({"line_items": [{"quantity": "1" * 8000 + "x"} for _ in range(4)]})
    assert run(answer)["line_items"] == 0.0 and score.score_document_v2(GT, answer)["line_items"] == 0.0
    assert time.perf_counter() - started < 2.0


def test_numeric_strings_still_mean_what_they_meant():
    # The pattern accepts exactly the strings that the previous one accepted.
    before = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
    for size in range(7):
        for chars in itertools.product("1.eE+-x", repeat=size):
            text = "".join(chars)
            assert bool(score.NUMBER_TEXT.fullmatch(text)) == bool(before.fullmatch(text)), text


def test_nan_and_infinity_are_not_json():
    text = json.dumps(PLAIN).replace(json.dumps(PLAIN["grand_total"]), "NaN", 1)
    assert "NaN" in text and score.parse_output(text) == ({}, 0.0)
    r = run(text)
    assert r["json"] == r["header"] == r["line_items"] == 0.0
    for constant in ("Infinity", "-Infinity"):
        assert score.parse_output(json.dumps(PLAIN).replace(json.dumps(PLAIN["grand_total"]), constant, 1)) == ({}, 0.0)
