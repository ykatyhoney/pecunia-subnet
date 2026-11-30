"""Tests for score-v2: straight-through, the worst capture of an invoice, and the exam mean."""
import copy
import json

import pytest

from pecunia import scoring as score

GT_PATH = score.qc.SCHEMA_DIR / "examples" / "de_invoice_two_vat_rates.json"
GT = score.qc.load_json(GT_PATH)
PLAIN = json.loads(GT_PATH.read_text(encoding="utf-8"))


def run(pred) -> dict:
    return score.score_document_v2(GT, pred if isinstance(pred, str) else json.dumps(pred, ensure_ascii=False))


def changed(**updates) -> dict:
    pred = copy.deepcopy(PLAIN)
    pred.update(updates)
    return pred


def with_line(index: int, **updates) -> dict:
    pred = copy.deepcopy(PLAIN)
    pred["line_items"][index].update(updates)
    return pred


def test_the_weights_add_up_and_every_category_is_weighed():
    assert sum(score.WEIGHTS_V2.values()) == pytest.approx(1.0)
    assert set(score.BASE_CATEGORIES_V2) | {"worst_capture"} == set(score.WEIGHTS_V2)


def test_a_perfect_answer_is_straight_through():
    r = run(PLAIN)
    assert all(r[c] == 1.0 for c in score.BASE_CATEGORIES_V2) and r["base"] == 1.0


def test_one_wrong_amount_ends_straight_through():
    r = run(changed(grand_total=PLAIN["grand_total"] + 1))
    assert r["straight_core"] == r["straight_full"] == 0.0
    assert r["line_items"] == 1.0 and 0.5 < r["base"] < 0.75  # the fields are still mostly right; the document is not


def test_a_wrong_line_keeps_the_core():
    r = run(with_line(1, quantity=PLAIN["line_items"][1]["quantity"] + 1))
    assert (r["straight_core"], r["straight_full"]) == (1.0, 0.0)


def test_a_missing_or_an_extra_line_is_not_full():
    assert run(changed(line_items=PLAIN["line_items"][:-1]))["straight_full"] == 0.0
    junk = dict(dict.fromkeys(score.LINE_FIELDS), description="Versandkosten")
    r = run(changed(line_items=PLAIN["line_items"] + [junk]))
    assert (r["straight_core"], r["straight_full"]) == (1.0, 0.0)


def test_line_order_does_not_matter():
    assert run(changed(line_items=PLAIN["line_items"][::-1]))["straight_full"] == 1.0


def test_lines_with_the_same_numbers_pair_by_description():
    gt = copy.deepcopy(GT)
    gt["line_items"][1] = dict(gt["line_items"][0], description="Aktenordner breit, grau")  # same numbers twice
    pred = json.loads(json.dumps(gt, default=float))
    pred["line_items"][0], pred["line_items"][1] = pred["line_items"][1], pred["line_items"][0]
    assert score.score_document_v2(gt, json.dumps(pred))["straight_full"] == 1.0
    pred["line_items"][1]["description"] = pred["line_items"][0]["description"]  # one description given twice
    assert score.score_document_v2(gt, json.dumps(pred))["straight_full"] == 0.0


def test_a_name_may_be_slightly_off_but_a_number_may_not():
    assert run(changed(supplier=dict(PLAIN["supplier"], name="Burobedarf Müller GmbH")))["straight_core"] == 1.0
    assert run(changed(supplier=dict(PLAIN["supplier"], name="Müller")))["straight_core"] == 0.0
    assert run(changed(supplier=dict(PLAIN["supplier"], tax_id="DE 123 456 789")))["straight_core"] == 1.0
    assert run(changed(invoice_number="RE-2024-00188"))["straight_core"] == 0.0
    assert run(changed(invoice_date="14.03.2024"))["straight_core"] == 0.0


def test_an_invented_value_ends_straight_through():
    assert run(changed(amount_due=PLAIN["grand_total"]))["straight_core"] == 0.0  # the document prints no amount due
    assert run(changed(purchase_order_number="PO-1"))["straight_core"] == 0.0


def test_a_missing_tax_line_ends_the_core():
    assert run(changed(tax_breakdown=PLAIN["tax_breakdown"][:1]))["straight_core"] == 0.0
    assert run(changed(tax_breakdown=PLAIN["tax_breakdown"][::-1]))["straight_core"] == 1.0


def test_text_outside_the_core_costs_points_but_not_straight_through():
    r = run(changed(payment_terms="sofort", customer=dict(PLAIN["customer"], address="Köln")))
    assert r["straight_core"] == r["straight_full"] == 1.0 and r["header"] < 1.0


def test_a_description_must_stay_recognisable():
    typo = PLAIN["line_items"][0]["description"].replace("Druckerpapier", "Druckerpapler")
    assert run(with_line(0, description=typo))["straight_full"] == 1.0
    assert run(with_line(0, description="Papier"))["straight_full"] == 0.0
    assert run(with_line(0, unit="Karton"))["straight_full"] == 1.0  # the unit is scored, but not part of straight-through


def test_output_that_cannot_be_read_is_straight_through_on_nothing():
    for output in ("Sorry, I cannot read this invoice.", "[]", "{}"):
        r = run(output)
        assert r["straight_core"] == r["straight_full"] == 0.0 and r["base"] < 0.05


def test_a_fenced_answer_loses_validity_only():
    r = run("```json\n" + json.dumps(PLAIN) + "\n```")
    assert r["json"] == 0.5 and r["straight_core"] == r["straight_full"] == 1.0


def test_a_document_that_prints_no_lines_is_full_when_none_are_given():
    gt = dict(copy.deepcopy(GT), line_items=[], subtotal=None)
    pred = json.loads(json.dumps(gt, default=float))
    assert score.score_document_v2(gt, json.dumps(pred))["straight_full"] == 1.0
    pred["line_items"] = [dict(dict.fromkeys(score.LINE_FIELDS), description="x")]
    assert score.score_document_v2(gt, json.dumps(pred))["straight_full"] == 0.0


def test_the_worst_capture_of_an_invoice_counts_for_all_its_captures():
    perfect, wrong = json.dumps(PLAIN), json.dumps(changed(grand_total=1.0, invoice_number="?"))
    items = [("pdf", "pdf", GT, perfect, ()), ("scan", "pdf", GT, perfect, ()), ("photo", "pdf", GT, wrong, ()),
             ("other", "", GT, perfect, ())]
    scored = score.score_documents_v2(items)
    low = scored["photo"]["base"]
    assert low < 0.8 and all(scored[d]["worst_capture"] == low for d in ("pdf", "scan", "photo"))
    assert scored["pdf"]["score"] == pytest.approx(0.9 + 0.1 * low)   # right itself, but its invoice was not read
    assert scored["photo"]["score"] == pytest.approx(low)
    assert scored["other"]["worst_capture"] is None and scored["other"]["score"] == 1.0  # the only capture of its invoice


def test_the_exam_mean_follows_the_document_weights():
    assert score.exam_mean({"a": 1.0, "b": 0.0}, {"a": 0.75, "b": 0.25}) == pytest.approx(0.75)
    assert score.exam_mean({"a": 1.0, "x": 0.0}, {"a": 0.5, "b": 0.5}) == pytest.approx(1.0)  # only shared documents
    assert score.exam_mean({}, {"a": 1.0}) is None


def test_slices_are_reported_per_dimension_and_part():
    entries = {f"d{i}": {"document_id": f"d{i}", "language": lang, "augmentation": [], "origin": "synthetic",
                         "difficulty": "easy", "document_type": "invoice", "is_multi_page": False}
               for i, lang in enumerate(["de", "de", "fr"])}
    report = score.slices_v2(entries, {"d0": 1.0, "d1": 0.5, "d2": 0.0}, {"d0": "open", "d1": "sealed", "d2": "sealed"})
    assert report["language"] == {"de": {"documents": 2, "score": 0.75}, "fr": {"documents": 1, "score": 0.0}}
    assert report["part"]["sealed"] == {"documents": 2, "score": 0.25}


def test_an_answer_that_breaks_the_scorer_costs_only_its_document(monkeypatch):
    real = score.score_document_v2

    def fragile(gt, output, known_exceptions=()):
        if output == "boom":
            raise RuntimeError("a scorer bug nobody has met yet")
        return real(gt, output, known_exceptions)
    monkeypatch.setattr(score, "score_document_v2", fragile)
    scored = score.score_documents_v2([("a", "", GT, json.dumps(PLAIN), ()), ("b", "", GT, "boom", ())])
    assert scored["a"]["score"] == 1.0 and scored["b"]["score"] == 0.0 and scored["b"]["straight_full"] == 0.0
