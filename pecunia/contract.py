"""The contract: what every miner's adapter and every validator's evaluation must agree on.

The subnet owner publishes a contract file. Miners check their adapters against it before submitting;
validators load it to fetch, run and rank adapters. Changing any field means a new contract version,
announced before the round that uses it; only `network`, `netuid` and `first_week`, which say where and from
when a contract runs rather than what it is, change without one.

The file's `version` says which contract it is, and this code runs these only (`load` refuses any other):

  contract-v1.3 (contract.json)       weekly competitions: paid submissions, each scored by one validator on
                                      documents it draws every week from a hidden pool on its disk (weekly.py),
                                      from the week `first_week` on
  contract-v1.1 (contract-v1.1.json)  the daily rules before it: a hidden benchmark, rounds counted in blocks

Both describe the same adapter package, model input and decoding, so the package checks, the hub and the engine
take either.

contract-v1.3 says how many documents a week's exam holds (`exam_documents`), not what they are: the exam's
make-up (EXAM_FIELDS) is in the subnet owner's exam file, which only validators hold, and `with_exam` adds it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "contract.json"
V1_PATH = Path(__file__).resolve().parent.parent / "contract-v1.1.json"
MAX_TIER = 20  # difficulty tiers run from 1 to this
WEEKLY_VERSION = "contract-v1.3"  # the weekly contract this code runs
V1_VERSION = "contract-v1.1"
EXAM_FIELDS = ("exam_country", "exam_tiers", "documents_per_tier", "exam_captures")  # from the exam file only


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
    max_seconds_per_document: int   # generation budget per document: every batch gets it for as many documents as a
                                    # full batch holds; documents still running then get an empty answer
    max_seconds_per_evaluation: int  # for all of one adapter's documents; those not started by then get none
    # Rounds and weights.
    round_blocks: int               # a round's documents stay fixed for this many blocks
    documents_per_round: int
    publish_grace_blocks: int       # wait after a commitment before fetching, so a miner can make the repo public
    max_retry_blocks: int           # a submission Hugging Face keeps failing on scores nothing after this many blocks
    max_evaluations_per_hotkey: int  # per round; later commitments from that hotkey wait for the next round
    first_mover_margin: float       # a submission must beat everything earlier, and the base model, by this much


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
    # Weeks follow the chain's clock (block timestamps, unix seconds).
    round_seconds: int              # one competition: a week
    round_offset_seconds: int       # weeks start at this offset into each round_seconds of unix time (432000: Tuesday)
    settle_seconds: int             # after a week closes: its shares are set by then, and hold until the next week's
    first_week: int | None          # the competition's first week (weekly.week_of); null: closed, nothing is paid
    # Submissions.
    submission_channel: int         # a submission is a paid commitment on this channel of the subnet (mechanism 0)
    submission_fee: int             # the least a submission must have paid, in rao (10^9 rao = 1 TAO)
    submissions_per_day: int        # per hotkey and UTC day, in chain order; later ones are refused and not refunded
    # The week's documents: the exam, and as many others to confirm each hotkey's best pack on.
    exam_documents: int             # the exam's documents; what they are is in the exam file, below
    # Pay.
    margin: float                   # a hotkey is paid only if its confirmed score beats the base model's by more
    pay: str                        # shares by confirmed score ("score"), or by gain over the base model ("gain")
    # The exam's make-up: never in the contract file, only in the validator's exam file (with_exam); None without it.
    exam_country: str | None = None         # drawn among documents of this country...
    exam_tiers: list | None = None          # ...of these difficulty tiers...
    documents_per_tier: int | None = None   # ...this many under each...
    exam_captures: list | None = None       # ...of which this many, in the same order, are scans or photos


def load(path: Path | str = DEFAULT_PATH) -> Contract | WeeklyContract:
    """The contract in the file, by its version: a WeeklyContract for WEEKLY_VERSION and a Contract for V1_VERSION.
    Any other version is refused: it needs another release of this code."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data.get("version") if isinstance(data, dict) else None
    if not isinstance(version, str):
        raise ValueError(f"{path}: not a contract file (no version)")
    kind = WeeklyContract if version == WEEKLY_VERSION else Contract if version == V1_VERSION else None
    if kind is None:
        raise ValueError(f"{path} is {version}, and this release of the code runs {WEEKLY_VERSION} and {V1_VERSION}: "
                         "use the contract file of this release, or the release made for that contract")
    names = {f.name for f in fields(kind)} - (set(EXAM_FIELDS) if kind is WeeklyContract else set())
    missing, unknown = sorted(names - data.keys()), sorted(data.keys() - names)
    if missing or unknown:
        raise ValueError(f"{path}: missing fields {missing}, unknown fields {unknown}")
    contract = kind(**data)
    if kind is WeeklyContract:
        check_weekly(contract, path)
    return contract


def subnet(contract, netuid: int | None, network: str | None) -> tuple[str, int]:
    """The network and subnet a command runs on: those the command line names, else the contract's. One of the two
    given without the other must be the contract's own, since a subnet id names another subnet on another network:
    so neither `--netuid` nor `--network` alone can take a command from the contract's subnet to another network's.
    Raises ValueError."""
    alone = (netuid is None) != (network is None)
    if alone and (netuid not in (None, contract.netuid) or network not in (None, contract.network)):
        given, wanted = (f"--netuid {netuid}", "--network") if netuid is not None else (f"--network {network}",
                                                                                         "--netuid")
        raise ValueError(f"{given} needs {wanted} as well: {contract.version} names "
                         + (f"subnet {contract.netuid} on {contract.network}" if contract.netuid is not None
                            else f"no subnet, on {contract.network}"))
    netuid = contract.netuid if netuid is None else netuid
    if netuid is None:
        raise ValueError(f"--netuid and --network are needed: {contract.version} names no subnet")
    return network or contract.network, netuid


def check_weekly(contract: WeeklyContract, path="contract") -> None:
    """Refuse a weekly contract whose numbers cannot describe a week."""
    day, problems = 86400, []
    if not isinstance(contract.network, str) or not contract.network:
        problems.append("network must name a network")
    if contract.netuid is not None and (type(contract.netuid) is not int or not 0 <= contract.netuid <= 65535):
        problems.append("netuid must be null or a subnet id")
    if contract.round_seconds <= 0 or contract.round_seconds % day or contract.round_offset_seconds % day:
        problems.append("round_seconds and round_offset_seconds must be whole days, so no day is in two weeks")
    if not 0 <= contract.round_offset_seconds < contract.round_seconds:
        problems.append("round_offset_seconds must be inside one round")
    if not 0 < contract.settle_seconds < contract.round_seconds:
        problems.append("settle_seconds must be above 0 and below round_seconds")
    if contract.first_week is not None and (type(contract.first_week) is not int or contract.first_week < 0):
        problems.append("first_week must be null (closed) or a week number, as weekly.week_of counts them")
    if type(contract.submission_channel) is not int or not 0 <= contract.submission_channel <= 255:
        problems.append("submission_channel must be a channel number, 0 to 255")
    if type(contract.submission_fee) is not int or contract.submission_fee < 1:
        problems.append("submission_fee must be a whole number of rao, at least 1")
    if type(contract.submissions_per_day) is not int or contract.submissions_per_day < 1:
        problems.append("submissions_per_day must be at least 1")
    if type(contract.exam_documents) is not int or contract.exam_documents < 1:
        problems.append("exam_documents must be at least 1")
    if type(contract.margin) not in (int, float) or not -1 < contract.margin < 1:
        problems.append("margin must be a number between -1 and 1")
    if contract.pay not in ("score", "gain"):
        problems.append('pay must be "score" or "gain"')
    if not problems and (contract.exam_documents * contract.max_seconds_per_document
                         > contract.max_seconds_per_evaluation):
        problems.append("max_seconds_per_evaluation must give every document of a week's exam its "
                        "max_seconds_per_document")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))


def with_exam(contract: WeeklyContract, path: Path | str) -> WeeklyContract:
    """The contract with the exam's make-up from the subnet owner's exam file: a JSON object of `contract`, the
    version it is made for, and EXAM_FIELDS. A file that cannot be read raises OSError; one of another contract, of
    any other fields, or whose exam does not hold the contract's exam_documents raises ValueError. There is no
    default: without the file no week can be drawn."""
    if not isinstance(contract, WeeklyContract):
        raise ValueError(f"{contract.version} has no weekly exam")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:  # not JSON, or not UTF-8
        raise ValueError(f"{path}: not an exam file ({exc})") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not an exam file")
    names = {"contract", *EXAM_FIELDS}
    missing, unknown = sorted(names - data.keys()), sorted(data.keys() - names)
    if missing or unknown:
        raise ValueError(f"{path}: missing fields {missing}, unknown fields {unknown}")
    if data["contract"] != contract.version:
        raise ValueError(f"{path} is the exam of {data['contract']!r}, not of {contract.version}")
    problems, tiers, most, captures = [], data["exam_tiers"], data["documents_per_tier"], data["exam_captures"]
    if (not isinstance(tiers, list) or not tiers or any(type(t) is not int or not 1 <= t <= MAX_TIER for t in tiers)
            or len(set(tiers)) != len(tiers)):
        problems.append(f"exam_tiers must list distinct tiers from 1 to {MAX_TIER}")
    if not isinstance(data["exam_country"], str) or not data["exam_country"]:
        problems.append("exam_country must name a country")
    if type(most) is not int or most < 1:
        problems.append("documents_per_tier must be at least 1")
    if (not isinstance(captures, list) or not isinstance(tiers, list) or len(captures) != len(tiers)
            or any(type(n) is not int or type(most) is not int or not 0 <= n <= most for n in captures)):
        problems.append("exam_captures must give, for each of exam_tiers in order, how many of its "
                        "documents_per_tier documents are scans or photos: from 0 to documents_per_tier")
    if not problems and len(tiers) * most != contract.exam_documents:
        problems.append(f"its exam holds {len(tiers) * most} documents, and {contract.version} has exam_documents "
                        f"{contract.exam_documents}")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return replace(contract, **{name: data[name] for name in EXAM_FIELDS})
