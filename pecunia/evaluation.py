"""Evaluating one adapter (or the plain base model) on a round's documents: evaluate() for contract-v1, which
returns a benchmark report, and examine() for contract-v2, which returns the score of every document."""
from __future__ import annotations

from pathlib import Path

from . import prompt, scoring
from .contract import Contract, ContractV2
from .inference import BenchmarkUnreadable, Engine


def check_versions(contract: Contract | ContractV2) -> None:
    """Refuse a contract naming a scorer, prompt or schema version other than the ones this code implements.
    A contract-v1 is scored with score-v1 and a contract-v2 with score-v2; neither can name the other's scorer."""
    scorer = scoring.SCORER_V2 if isinstance(contract, ContractV2) else scoring.SCORER_VERSION
    implemented = {"scorer_version": scorer, "prompt_version": prompt.PROMPT_VERSION,
                   "schema_version": scoring.SCHEMA_VERSION}
    wrong = [f"{name} {getattr(contract, name)!r} (this code implements {version!r})"
             for name, version in implemented.items() if getattr(contract, name) != version]
    if wrong:
        raise ValueError(f"{contract.version} needs another release of this code: " + "; ".join(wrong))


def evaluate(engine: Engine, adapter_dir: Path | None, documents: list, contract: Contract,
             chunk: int | None = None) -> dict:
    """The score-v1 report for the adapter on the documents (benchmark.Document), without per-document results.

    chunk: run the engine on this many documents at a time, each run with its own time budget (for pools
    larger than a round); by default one run, as a validator's round.
    """
    try:
        requests = [prompt.build(d, contract.max_pages) for d in documents]
    except OSError as exc:
        raise BenchmarkUnreadable(f"an OCR file could not be read: {str(exc)[:200]}") from None
    size = chunk or max(len(requests), 1)
    results = [r for start in range(0, len(requests), size) for r in engine.run(adapter_dir, requests[start:start + size])]
    # strict: an engine that returned too few results must fail the evaluation, not score a smaller benchmark
    latency = {d.id: r.seconds for d, r in zip(documents, results, strict=True)}
    report = scoring.score_benchmark([(d.entry, d.gt, r.text) for d, r in zip(documents, results, strict=True)], latency)
    del report["per_document"]
    return report


def examine(engine: Engine, adapter_dir: Path | None, documents: list, contract) -> tuple[dict, int]:
    """Run the adapter on exam documents (benchmark.Document) and score them with score-v2.

    Returns ({document id: its categories and "score"}, how many answers were cut off by the token or time
    limit). Give it whole lineages: a document's worst-capture category looks at the other captures of the same
    invoice among the documents given.
    """
    try:
        requests = [prompt.build(d, contract.max_pages) for d in documents]
    except OSError as exc:
        raise BenchmarkUnreadable(f"an OCR file could not be read: {str(exc)[:200]}") from None
    results = engine.run(adapter_dir, requests) if requests else []
    scored = scoring.score_documents_v2([(d.id, d.root, d.gt, r.text, d.entry.get("known_exceptions", ()))
                                         for d, r in zip(documents, results, strict=True)])
    return scored, sum(1 for r in results if r.cut_off)
