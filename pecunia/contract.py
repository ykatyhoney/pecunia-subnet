"""The round contract: what every miner's adapter and every validator's evaluation must agree on.

The subnet owner publishes a contract file. Miners check their adapters against it before submitting;
validators load it to fetch, run and rank adapters. Changing any field means a new contract version,
announced before the round that uses it.

Two contracts exist, and the file's `version` says which one it is:

  contract-v1 (contract.json)     one validator, a hidden benchmark on its disk, rounds counted in blocks
  contract-v2 (contract-v2.json)  a public exam per round that opens after the submission deadline, rounds
                                  on the clock, published reports, weights for proven progress (docs/rounds.md)

Both describe the same adapter package, model input and decoding, so the package checks, the hub and
the engine take either.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "contract.json"
V2_PATH = Path(__file__).resolve().parent.parent / "contract-v2.json"


@dataclass(frozen=True)
class Contract:
    version: str
    netuid: int | None              # None until the subnet is registered; validators can pass --netuid
    network: str
    # Every adapter is trained on and evaluated with this base model, pinned to one Hugging Face commit.
    base_model: str
    base_revision: str | None
    schema_version: str
    scorer_version: str
    prompt_version: str
    # Adapter package.
    max_lora_rank: int
    lora_module_pattern: str        # every LoRA-wrapped module path must match: language-model linear layers only
    num_layers: int                 # language-model layers of the base model
    module_shapes: dict             # "self_attn.q_proj" -> [in_features, out_features] of that linear layer
    max_adapter_bytes: int
    # Model input and decoding.
    max_pages: int                  # page images per document; OCR text covers every page
    max_image_pixels: int           # pages are resized to at most this many pixels before the model sees them
    max_new_tokens: int
    max_model_len: int
    max_seconds_per_document: int   # generation budget per document in a batch; later ones get an empty answer
    max_seconds_per_evaluation: int  # for all of one adapter's documents; those not started by then get none
    # Rounds and weights.
    round_blocks: int               # a round's documents stay fixed for this many blocks
    documents_per_round: int
    publish_grace_blocks: int       # wait after a commitment before fetching, so a miner can make the repo public
    max_retry_blocks: int           # a submission Hugging Face keeps failing on scores nothing after this many blocks
    max_evaluations_per_hotkey: int  # per round; later commitments from that hotkey wait for the next round
    first_mover_margin: float       # a submission must beat everything earlier, and the base model, by this much


@dataclass(frozen=True)
class ContractV2:
    version: str
    netuid: int | None
    network: str
    base_model: str
    base_revision: str | None
    schema_version: str
    scorer_version: str
    prompt_version: str
    # Adapter package, model input and decoding: as in contract-v1.
    max_lora_rank: int
    lora_module_pattern: str
    num_layers: int
    module_shapes: dict
    max_adapter_bytes: int
    max_pages: int
    max_image_pixels: int
    max_new_tokens: int
    max_model_len: int
    max_seconds_per_document: int
    max_seconds_per_evaluation: int
    publish_grace_blocks: int
    max_retry_blocks: int
    # Rounds follow the chain's clock (block timestamps, unix seconds).
    round_seconds: int              # one exam per round
    round_offset_seconds: int       # exams open at this offset into each round_seconds of unix time (0: 00:00 UTC)
    deadline_seconds: int           # commitments made later than this before the exam opens wait for the next round
    report_seconds: int             # after the exam opens: report hashes must be on chain, and reports are published
    settle_seconds: int             # after the exam opens: validators switch to the round's weights
    # The exam.
    part_weights: dict              # exam part -> its share of the exam score, e.g. {"open": 0.4, "sealed": 0.6}
    qualifier_documents: int        # every package runs these first; also the least evidence a record needs
    qualifier_gap: float            # a package this far below the best so far on the qualifier stops there
    baseline: dict | None           # {"repo", "revision", "sha256"} of the reference adapter; null: the base model
    exam_anchor: str | None         # "owner": only an exam whose digest the owner's hotkey committed by the deadline
    # Records and weights (weights-v2).
    evidence_rounds: int            # packages are compared on the documents both faced in this many last rounds
    record_margin: float            # a record's gain must exceed this at the confidence below
    record_confidence: float        # in standard errors: 2.33 is 99% one-sided
    credit_half_life: int           # rounds after which a record's credit counts half
    credit_floor: float             # the least a credit ever counts, as a share of itself
    burn_unearned: bool             # pay records only for recent progress and burn the rest
    full_payout_credit: float       # with burn_unearned: the sum of credit x freshness that pays out everything
    # Penalties.
    strike_rounds: int              # strikes older than this many rounds are forgotten
    strikes_for_cooldown: int       # this many strikes inside that window start a cooldown
    cooldown_rounds: int            # rounds a hotkey's new packages are not evaluated
    runaway_share: float            # share of documents cut off by the token or time limit that earns a strike
    # Reports.
    audit_share: float              # share of package-document pairs a validator in audit mode runs
    dispute_tolerance: float        # mean difference to the round's results beyond which a validator disputes them


def load(path: Path | str = DEFAULT_PATH) -> Contract | ContractV2:
    """The contract in the file: a ContractV2 if its version starts with "contract-v2", else a Contract."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    kind = ContractV2 if str(data.get("version", "")).startswith("contract-v2") else Contract
    names = {f.name for f in fields(kind)}
    missing, unknown = sorted(names - data.keys()), sorted(data.keys() - names)
    if missing or unknown:
        raise ValueError(f"{path}: missing fields {missing}, unknown fields {unknown}")
    contract = kind(**data)
    if kind is ContractV2:
        check_v2(contract, path)
    return contract


def check_v2(contract: ContractV2, path="contract") -> None:
    """Refuse a contract-v2 whose numbers cannot describe a round."""
    problems = []
    if not 0 < contract.deadline_seconds < contract.round_seconds:
        problems.append("deadline_seconds must be above 0 and below round_seconds")
    if not 0 < contract.report_seconds <= contract.settle_seconds <= contract.round_seconds - contract.deadline_seconds:
        problems.append("report_seconds <= settle_seconds, and both must end before the next round's deadline")
    if not 0 <= contract.round_offset_seconds < contract.round_seconds:
        problems.append("round_offset_seconds must be inside one round")
    weights = contract.part_weights
    if (not isinstance(weights, dict) or not weights
            or any(type(w) not in (int, float) or w <= 0 for w in weights.values())):
        problems.append("part_weights must map at least one exam part to a positive weight")
    if contract.baseline is not None and (not isinstance(contract.baseline, dict)
                                          or set(contract.baseline) != {"repo", "revision", "sha256"}):
        problems.append('baseline must be null or {"repo", "revision", "sha256"}')
    if contract.exam_anchor not in (None, "owner"):
        problems.append('exam_anchor must be "owner" or null')
    if contract.evidence_rounds < 1 or contract.credit_half_life < 1 or contract.qualifier_documents < 2:
        problems.append("evidence_rounds and credit_half_life must be at least 1, qualifier_documents at least 2")
    if not 0 <= contract.credit_floor <= 1 or contract.full_payout_credit <= 0:
        problems.append("credit_floor must be from 0 to 1 and full_payout_credit above 0")
    if contract.strikes_for_cooldown < 1 or contract.cooldown_rounds < 0 or contract.strike_rounds < 1:
        problems.append("strikes_for_cooldown and strike_rounds must be at least 1, cooldown_rounds at least 0")
    if not 0 < contract.runaway_share <= 1 or not 0 < contract.audit_share <= 1:
        problems.append("runaway_share and audit_share must be above 0 and at most 1")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
