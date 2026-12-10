# Scoring Specification (score-v1 and score-v1.1)

How validators turn a model's output into a score. The reference implementation is [pecunia/scoring.py](../pecunia/scoring.py), with tests in [tests/test_scoring.py](../tests/test_scoring.py). The output format and the annotation rules (what counts as printed, signs, units) are the prompt's: `SKELETON` and `SYSTEM` in [pecunia/prompt.py](../pecunia/prompt.py). The invoice-v1 schema file and `qc.py` that the scorer loads are in pecunia-datasets, which is private to the subnet owner. This document only covers how outputs are compared with the ground truth.

## 1. Categories and weights

For every benchmark document, the model's raw output text is compared with that document's invoice-v1 ground truth.

| Category | Weight | Scored per | Measures |
| --- | --- | --- | --- |
| `line_items` | 30% | document | Line items paired with the ground truth, all eight fields |
| `header` | 20% | document | Document type, numbers, dates, parties, totals |
| `vat` | 15% | document | Tax treatment, tax IDs, tax total and VAT breakdown |
| `math` | 15% | document | Arithmetic consistency of the output |
| `json` | 5% | document | Bare, schema-valid JSON |
| `generalization` | 10% | benchmark | Accuracy balanced across languages, capture types, difficulty, document types and page counts |
| `speed` | 5% | benchmark | Inference time per page, counted only as far as the output is right |

A document category's score is its mean over the documents where it applies. The **final score** is the weighted sum of the category scores, divided by the total weight of the categories available. Speed, for example, is left out when latency was not measured, and the other weights scale up.

## 2. Reading the output

The output must be a single JSON object that conforms to invoice-v1, with nothing around it.

| Output | `json` score | Fields |
| --- | --- | --- |
| Bare JSON object, valid against the schema | 1 | Scored |
| Readable JSON object, but wrapped in a ```` ``` ```` fence or not schema-valid (missing or extra keys, wrong types) | 0.5 | Scored as far as they can be read: a numeric string such as `"231.78"` reads as a number, a missing key as null. Only plain ASCII numbers do (an optional sign, digits, a decimal point, an exponent): `"2_3_1.78"`, `"231,78"` and digits of other scripts are not numbers |
| Not a JSON object, or longer than 1,000,000 characters. `NaN` and `Infinity` are not JSON | 0 | All score 0 |

## 3. Comparing values

**Nulls.** Only printed values may be extracted, so predicting a value the document does not show costs as much as missing one.

| Ground truth | Prediction | Field score |
| --- | --- | --- |
| null | null, missing or empty string | Not counted |
| value | null | 0 |
| null | value | 0 |
| value | value | By comparison type, below |

**Comparison types.**

| Type | Used for | Rule |
| --- | --- | --- |
| amount | Money fields | 1 if equal after rounding both half-up to the currency's minor unit (cents for EUR), else 0. The sign must match |
| number | Quantity, rates | 1 if numerically equal (`19` = `19.0`), else 0 |
| date | Dates | 1 if exactly the ground-truth ISO date (`YYYY-MM-DD`), ignoring surrounding whitespace, else 0 |
| code | Currency, country, tax type | 1 if equal ignoring case and surrounding whitespace (after Unicode NFKC normalisation), else 0 |
| enum | Document type | 1 if equal ignoring case and surrounding whitespace, else 0 |
| bool | `prices_include_tax` | 1 if equal; the strings `"true"` and `"false"` (any case) count as booleans. Else 0 |
| id | Invoice number, PO number | 1 if equal after Unicode NFKC normalisation, ignoring whitespace and case, else 0 |
| tax_id | VAT IDs | 1 if equal after Unicode NFKC normalisation, ignoring whitespace, `.`, `-`, `/` and case, else 0 |
| text | Names, addresses, payment terms, descriptions, units | ANLS: 1 − normalised Levenshtein distance, after Unicode NFKC normalisation, case folding and collapsing whitespace. 0 when the distance is 0.5 or more |

Example: `"Burobedarf Müller GmbH"` against `"Bürobedarf Müller GmbH"` is one edit in 22 characters and scores 0.955.

## 4. Header fields (20%)

Weighted mean of the field scores, leaving out fields that are not counted.

| Field | Type | Weight |
| --- | --- | --- |
| `grand_total` | amount | 3 |
| `invoice_number` | id | 2 |
| `invoice_date` | date | 2 |
| `supplier.name`, `customer.name` | text | 2 each |
| `subtotal`, `amount_due` | amount | 2 each |
| `document_type` | enum | 1 |
| `due_date` | date | 1 |
| `currency`, `supplier.country`, `customer.country` | code | 1 each |
| `purchase_order_number` | id | 1 |
| `payment_terms`, `supplier.address`, `customer.address` | text | 1 each |
| `discount_total`, `shipping_and_fees`, `amount_paid` | amount | 1 each |

## 5. VAT / tax (15%)

Weighted mean, leaving out parts that are not counted.

| Part | Type | Weight |
| --- | --- | --- |
| `tax_total` | amount | 3 |
| `tax_breakdown` | List score (§6) over `tax_type` (code), `rate` (number), `taxable_amount` and `tax_amount` (amount) | 3 |
| `supplier.tax_id` | tax_id | 2 |
| `customer.tax_id` | tax_id | 1 |
| `prices_include_tax` | bool | 1 |

## 6. Line items (30%) and other lists

1. **Pair score.** A predicted entry and a ground-truth entry score the mean of their field scores, leaving out fields that are null on both sides. Line items have eight fields: `description`, `unit` (text), `quantity`, `tax_rate` (number), `unit_price`, `net_amount`, `tax_amount`, `total` (amount).
2. **Pairing.** Each entry is paired with at most one entry on the other side, choosing the pairs that maximise the summed pair score (Hungarian method). Order does not matter.
3. **List score** = 2 × (sum of the pair scores) / (ground-truth entries + predicted entries). Missing and extra entries both cost: with 3 lines in the ground truth, predicting 2 of them perfectly scores 2 × 2 / 5 = 0.8, and predicting all 3 plus one invented line scores 2 × 3 / 7 = 0.857.

The list score is not counted when both lists are empty, and is 0 when only one of them is. Predicted entries beyond the 500th count in the denominator but are never paired.

The report also gives each line-item field's mean score over the paired lines, as a diagnostic.

## 7. Math consistency (15%)

Runs the financial checks of `qc.py` (pecunia-datasets, private to the subnet owner) on the prediction, with the same tolerances it applies to the ground truth.

- **Applicable checks** are those that run and pass on the ground truth, minus the document's `known_exceptions` from the manifest.
- **Each applicable check** scores the number of instances passed on the prediction divided by the larger of the prediction's and the ground truth's number of instances. Per-line checks have one instance per line, so leaving lines out does not raise the score. A check that cannot run on the prediction, because its inputs are missing, scores 0.
- **The math score** is the mean over the applicable checks. It is not counted when there are none.

An output can be consistent and still wrong; the header and line-item scores catch that.

## 8. JSON validity (5%)

As in §2: 1, 0.5 or 0 per document.

## 9. Generalization (10%)

1. **Document accuracy** is the weighted mean of the five document categories, using their weights (30, 20, 15, 15, 5) over the categories that apply.
2. **Slices.** The benchmark is split by language, capture, difficulty, document type, and single- or multi-page. Capture is `scan` or `photo` for documents that were printed and re-captured (their manifest `augmentation` has a step starting with `scan:` or `photo:`), `augmented` for other augmented documents (rotation, compression and so on), and `original` otherwise. Slices with fewer than 10 documents are ignored; official runs always use 10.
3. **Per dimension** with at least two slices left: the mean of the slice accuracies, so each slice counts equally whatever its size.
4. **Generalization** is the mean over those dimensions. If no dimension has two slices, it is the overall mean accuracy.

A model that does well on clean PDFs but poorly on photos, a minority language or multi-page documents loses more here than in the plain average.

## 10. Speed (5%)

- **Per document:** inference seconds divided by pages. Full credit at 4 s per page or less, zero at 20 s or more, linear in between. A document without a measurement (timeout, crash) scores 0.
- **Accuracy-weighted:** the per-document value is multiplied by that document's accuracy, so fast wrong answers earn nothing.
- **Speed** is the mean over documents.

The budgets are placeholders until the reference validator hardware is fixed; they will be set per round.

## 11. Report and confidentiality

`python -m pecunia.scoring` ([pecunia/scoring.py](../pecunia/scoring.py)) prints a summary and, with `--out`, writes a JSON report. It contains:
- the scorer version, the slice threshold, and SHA-256 hashes of the pecunia-datasets files the scores depend on (`invoice-v1.schema.json`, `qc.py`);
- the final score, the category scores and the weights;
- each line-item field's mean score;
- the slice accuracies with their document counts (slices of 10 or more documents only);
- the number of missing predictions.

`--per-document` adds per-document scores. Both are for internal analysis. Publish only the final and category scores per miner and round. Slice accuracies name the slices the hidden set holds at least 10 documents of, which is its make-up, so publish them only for slices the subnet owner has made public. Never publish per-document results, document counts, or anything else that reveals individual hidden documents or the make-up of the hidden set.

## 12. Running it

```bash
python -m pecunia.scoring --manifest <pool>/manifests/<name>.jsonl --predictions <dir> \
    --latency latency.json --out report.json
python -m pytest tests   # tests
```

`<dir>` holds one file per document, `<document_id>.json`, containing the model's raw output. `latency.json` maps `document_id` to inference seconds. The scorer needs a checkout of pecunia-datasets next to this repository for the schema and `qc.py` (or set `PECUNIA_DATASETS`), so only the subnet owner's validator can run it.

## 13. Versioning

This is **score-v1**, with its per-document form **score-v1.1** (§15). Any change to rules, weights or thresholds gets a new version, announced before the round or week that uses it. Every report states the version it was scored with.

The scores also depend on the invoice-v1 schema and `qc.py` from pecunia-datasets. Each report records the hashes of those two files as the scorer loaded them, so results scored against different revisions can be told apart, and a validator starts its round over when they change (the change takes effect when it restarts). The contract does not pin a pecunia-datasets revision (submission-contract.md §8).

## 14. Open points

- **Speed budgets:** to be set once the reference validator hardware is fixed.
- **Field weights within header and VAT:** a first judgement; review them after the first rounds.
- **Document variants:** a scanned or photographed invoice and its PDF currently count as separate documents. They could instead be weighted as one invoice.
- **Partial credit for amounts:** amounts are exact to the cent, with no credit for near misses.

## 15. score-v1.1 (contract-v1.2)

contract-v1.2 ([weekly.md](weekly.md)) scores every document on its own, and a submission by the mean of its documents' scores. score-v1.1 keeps every rule of score-v1 that applies to one document (§2 to §8, and the per-document speed of §10) and leaves out what needs a whole benchmark:

- **A document's score** is the weighted mean of its five document categories and its speed, with score-v1's weights (line items 30, header 20, VAT 15, math 15, JSON 5, speed 5), over the categories that apply to it. Its speed is §10's per-document value times its accuracy.
- **Generalization (§9) is not used:** it measures the slices of a whole benchmark, which one document does not have.
- **A submission's score** is the plain mean of its documents' scores: on a week's exam every document weighs the same, whatever its tier.
- **Right or not.** A document counts as right when its accuracy (§9, step 1) is 1. That, and a digest of the answer, are used only by the copy check of [weekly.md](weekly.md) §5.

Code: `document_score()` and `answer_digest()` in [pecunia/scoring.py](../pecunia/scoring.py), and `score_week()` in [pecunia/evaluation.py](../pecunia/evaluation.py). contract-v1.2 names it in `scorer_version`, and the code's `SCORER_V11` must match.
