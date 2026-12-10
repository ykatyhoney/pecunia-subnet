"""The round contract: what every miner's adapter and every validator's evaluation must agree on.

The subnet owner publishes a contract file. Miners check their adapters against it before submitting;
validators load it to fetch, run and rank adapters. Changing any field means a new contract version,
announced before the round that uses it.

The file's `version` says which contract it is:

  contract-v1.2 (contract.json)       weekly competitions: paid submissions, each scored by one validator on
                                      documents it draws every week from a hidden pool on its disk (weekly.py)
  contract-v1.1 (contract-v1.1.json)  the daily rules before it: a hidden benchmark, rounds counted in blocks
  contract-v2 (contract-v2.json)      a public exam per round that opens after the submission deadline, rounds
                                      on the clock, published reports, weights for proven progress (docs/rounds.md)

All describe the same adapter package, model input and decoding, so the package checks, the hub and the engine
take any of them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "contract.json"
V1_PATH = Path(__file__).resolve().parent.parent / "contract-v1.1.json"
V2_PATH = Path(__file__).resolve().parent.parent / "contract-v2.json"
MAX_TIER = 20  # difficulty tiers run from 1 to this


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
    # Penalties.
    strike_rounds: int              # strikes older than this many rounds are forgotten
    strikes_for_cooldown: int       # this many strikes inside that window start a cooldown
    cooldown_rounds: int            # rounds a hotkey's new packages are not evaluated
    runaway_share: float            # share of documents cut off by the token or time limit that earns a strike
    # Reports.
    audit_share: float              # share of package-document pairs a validator in audit mode runs
    dispute_tolerance: float        # mean difference to the round's results beyond which a validator disputes them


@dataclass(frozen=True)
class WeeklyContract:
    version: str
    netuid: int | None
    network: str
    base_model: str
    base_revision: str | None
    schema_version: str
    scorer_version: str
    prompt_version: str
    # Adapter package, model input and decoding: as in contract-v1.1.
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
    # Weeks follow the chain's clock (block timestamps, unix seconds); the names are contract-v2's for its rounds.
    round_seconds: int              # one competition: a week
    round_offset_seconds: int       # weeks start at this offset into each round_seconds of unix time (432000: Tuesday)
    settle_seconds: int             # after a week closes: its shares are set by then, and hold until the next week's
    # Submissions.
    submission_channel: int         # a submission is a paid commitment on this channel of the subnet (mechanism 0)
    submission_fee: int             # the least a submission must have paid, in rao (10^9 rao = 1 TAO)
    submissions_per_day: int        # per hotkey and UTC day, in chain order; later ones are refused and not refunded
    # The week's documents: the exam, and as many others to confirm each hotkey's best pack on.
    exam_country: str               # drawn among original documents of this country...
    exam_tiers: list                # ...of these difficulty tiers...
    documents_per_tier: int         # ...this many of each tier
    # Pay.
    margin: float                   # a hotkey is paid only if its confirmed score beats the base model's by more
    pay: str                        # shares by confirmed score ("score"), or by gain over the base model ("gain")


def load(path: Path | str = DEFAULT_PATH) -> Contract | ContractV2 | WeeklyContract:
    """The contract in the file, by its version: a ContractV2 for "contract-v2…", a WeeklyContract for
    "contract-v1.2", else a Contract."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = str(data.get("version", ""))
    kind = (ContractV2 if version.startswith("contract-v2")
            else WeeklyContract if version == "contract-v1.2" else Contract)
    names = {f.name for f in fields(kind)}
    missing, unknown = sorted(names - data.keys()), sorted(data.keys() - names)
    if missing or unknown:
        raise ValueError(f"{path}: missing fields {missing}, unknown fields {unknown}")
    contract = kind(**data)
    if kind is ContractV2:
        check_v2(contract, path)
    if kind is WeeklyContract:
        check_weekly(contract, path)
    return contract


def check_weekly(contract: WeeklyContract, path="contract") -> None:
    """Refuse a contract-v1.2 whose numbers cannot describe a week."""
    day, problems = 86400, []
    if contract.round_seconds <= 0 or contract.round_seconds % day or contract.round_offset_seconds % day:
        problems.append("round_seconds and round_offset_seconds must be whole days, so no day is in two weeks")
    if not 0 <= contract.round_offset_seconds < contract.round_seconds:
        problems.append("round_offset_seconds must be inside one round")
    if not 0 < contract.settle_seconds < contract.round_seconds:
        problems.append("settle_seconds must be above 0 and below round_seconds")
    if type(contract.submission_channel) is not int or not 0 <= contract.submission_channel <= 255:
        problems.append("submission_channel must be a channel number, 0 to 255")
    if type(contract.submission_fee) is not int or contract.submission_fee < 1:
        problems.append("submission_fee must be a whole number of rao, at least 1")
    if type(contract.submissions_per_day) is not int or contract.submissions_per_day < 1:
        problems.append("submissions_per_day must be at least 1")
    tiers = contract.exam_tiers
    if (not isinstance(tiers, list) or not tiers or len(set(tiers)) != len(tiers)
            or any(type(t) is not int or not 1 <= t <= MAX_TIER for t in tiers)):
        problems.append(f"exam_tiers must list distinct tiers from 1 to {MAX_TIER}")
    if not isinstance(contract.exam_country, str) or not contract.exam_country:
        problems.append("exam_country must name a country")
    if type(contract.documents_per_tier) is not int or contract.documents_per_tier < 1:
        problems.append("documents_per_tier must be at least 1")
    if type(contract.margin) not in (int, float) or not -1 < contract.margin < 1:
        problems.append("margin must be a number between -1 and 1")
    if contract.pay not in ("score", "gain"):
        problems.append('pay must be "score" or "gain"')
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))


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
    if not 0 <= contract.credit_floor <= 1:
        problems.append("credit_floor must be from 0 to 1")
    if contract.strikes_for_cooldown < 1 or contract.cooldown_rounds < 0 or contract.strike_rounds < 1:
        problems.append("strikes_for_cooldown and strike_rounds must be at least 1, cooldown_rounds at least 0")
    if not 0 < contract.runaway_share <= 1 or not 0 < contract.audit_share <= 1:
        problems.append("runaway_share and audit_share must be above 0 and at most 1")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
