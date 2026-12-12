"""Evaluating one adapter (or the plain base model) on a round's documents: evaluate() for contract-v1.1, which
returns a benchmark report, and score_week() for the weekly contract, which returns what the week needs of every
document."""
from __future__ import annotations

from pathlib import Path

from . import prompt, scoring, weekly
from .contract import Contract, WeeklyContract
from .inference import BenchmarkUnreadable, Engine


def check_versions(contract: Contract | WeeklyContract) -> None:
    """Refuse a contract naming a scorer, prompt or schema version other than the ones this code implements.
    A contract-v1.1 is scored with score-v1, and the weekly contract with score-v1.1."""
    scorer = scoring.SCORER_V11 if isinstance(contract, WeeklyContract) else scoring.SCORER_VERSION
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


def score_week(engine: Engine, adapter_dir: Path | None, documents: list, contract) -> list[dict]:
    """Run the adapter on a week's documents (benchmark.Document, in one run) and score them with score-v1.1.

    Returns, in the documents' order, {"id", "tier", "score", "right": every field right, "answer": a digest of the
    answer (None if there was none), "cut_off": stopped by the token or time limit}, and how the document ran:
    "seconds", "tokens", "finish", "timed_out" and "batch" (inference.Result). The pack's score is the mean of the
    scores (weekly.mean_score). These records stay in the validator's state; the status heartbeat carries none."""
    try:
        requests = [prompt.build(d, contract.max_pages) for d in documents]
    except OSError as exc:
        raise BenchmarkUnreadable(f"an OCR file could not be read: {str(exc)[:200]}") from None
    results = engine.run(adapter_dir, requests) if requests else []
    found = []
    for d, r in zip(documents, results, strict=True):
        result = scoring.score_document_or_zero(d.gt, r.text, d.entry["known_exceptions"])
        found.append({"id": d.id, "tier": weekly.tier_of(d.entry),
                      "score": scoring.document_score(result, r.seconds, d.entry["page_count"]),
                      "right": (result["accuracy"] or 0.0) >= 1 - 1e-9,
                      "answer": None if r.cut_off else scoring.answer_digest(r.text), "cut_off": bool(r.cut_off),
                      "seconds": r.seconds, "tokens": r.tokens, "finish": r.finish, "timed_out": bool(r.timed_out),
                      "batch": r.batch})
    return found
