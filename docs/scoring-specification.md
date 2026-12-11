# Scoring (score-v1 and score-v1.1)

What validators score. The score is defined by the code, [pecunia/scoring.py](../pecunia/scoring.py), with its tests in [tests/test_scoring.py](../tests/test_scoring.py). The output format and the annotation rules are the prompt's: `SKELETON` and `SYSTEM` in [pecunia/prompt.py](../pecunia/prompt.py). The invoice-v1 schema file and the checks the scorer loads are in the private datasets folder (set by `PECUNIA_DATASETS`), which is private to the subnet owner.

## What is scored

The model's raw answer to a document is compared with that document's invoice-v1 ground truth:

- **Fields:** the header (document type, numbers, dates, parties, totals), the tax details and the line items, each value against the ground truth's. Values follow the prompt's rules; a value the document does not print is `null`.
- **Arithmetic:** whether the answer's amounts add up.
- **Format:** one bare JSON object that follows the schema, with nothing around it. An answer that is not a JSON object scores nothing.
- **Speed:** how long the answer took, counted only as far as the answer is right.

## score-v1.1 (contract-v1.3)

Under contract-v1.3 ([weekly.md](weekly.md)) each document gets a score from 0 to 1, and a submission's final score is the mean of its scores on the week's exam documents. Code: `document_score()` in [pecunia/scoring.py](../pecunia/scoring.py) and `score_week()` in [pecunia/evaluation.py](../pecunia/evaluation.py). The contract names it in `scorer_version`, and the code's `SCORER_V11` must match.

## score-v1 (contract-v1.1)

contract-v1.1 scores a submission on the whole benchmark at once, and also counts how evenly its answers hold up across kinds of documents. Code: `score_benchmark()` in [pecunia/scoring.py](../pecunia/scoring.py).

## Versions

Any change to the rules gets a new version, announced before the round or week that uses it. The scores also depend on the schema and checks from the private datasets folder: validators record the hashes of those files as they loaded them (`contract_hashes()`), and start a round over when they change.

## What is published

A submission's final score, and nothing else: never a document's score, document counts, or anything else that reveals the hidden documents or what the hidden set is made of. `python -m pecunia.scoring` scores a folder of answers against a pool for the subnet owner's own analysis; it needs the private datasets folder.
