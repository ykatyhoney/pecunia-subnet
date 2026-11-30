"""Pack pools into the exam of one round (contract-v2).

An exam is a folder a validator reads with --exams: the documents of every part, a list of all files with
their hashes, and the qualifier every package runs first (pecunia/exam.py). This script builds that folder
from pools in the pecunia-datasets layout, one or more manifests per exam part:

  python scripts/make_exam.py --round 20778 --out /data/exams/20778 \
      --part open=/data/open/manifests/day.jsonl --part sealed=/data/sealed/manifests/day.jsonl

Only annotated documents are packed, with their page, OCR and annotation files. Run scripts/preprocess_ocr.py
on the pools first: validators give the model the stored OCR text. The parts must be the ones the contract
weighs (part_weights). --round takes a round number, or "next" for the first round whose deadline has not
passed by this machine's clock.

This packs an exam; it does not publish or seal it. Keeping the sealed part unreadable until the round
opens (the time lock, docs/rounds.md §9) is the publisher's job.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runs from a checkout without installing

from pecunia import contract as contracts, exam as exams, rounds  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", required=True, help='round number, or "next"')
    parser.add_argument("--out", required=True, help="empty folder for the exam, usually <exams>/<round>")
    parser.add_argument("--part", action="append", required=True, metavar="NAME=MANIFEST[,MANIFEST...]",
                        help="an exam part and the manifest files of its documents; repeat for each part")
    parser.add_argument("--contract", default=str(contracts.V2_PATH))
    parser.add_argument("--seed", help="seed of the qualifier draw (default: derived from the round)")
    args = parser.parse_args(argv)

    contract = contracts.load(args.contract)
    if not isinstance(contract, contracts.ContractV2):
        parser.error(f"{args.contract} is {contract.version}; exams belong to contract-v2")
    if args.round == "next":
        round_index = rounds.upcoming(contract, time.time()).index
    elif args.round.isdigit():
        round_index = int(args.round)
    else:
        parser.error('--round takes a number or "next"')
    parts = {}
    for item in args.part:
        name, _, manifests = item.partition("=")
        if not name or not manifests:
            parser.error(f"--part takes NAME=MANIFEST[,MANIFEST...], not {item!r}")
        if name not in contract.part_weights:
            parser.error(f"the contract weighs the parts {sorted(contract.part_weights)}, not {name!r}")
        parts.setdefault(name, []).extend(Path(m) for m in manifests.split(","))
    try:
        index = exams.build(Path(args.out), round_index, parts, contract.qualifier_documents, args.seed)
        exam = exams.load(Path(args.out), round_index, contract)
    except (exams.ExamError, OSError) as exc:
        sys.exit(f"the exam could not be built: {exc}")
    rnd = rounds.at(contract, round_index)
    counts = {name: sum(1 for p in exam.part.values() if p == name) for name in sorted(set(exam.part.values()))}
    without_ocr = sum(1 for d in exam.documents if not d.ocr)
    print(f"{index}: round {round_index}, {len(exam.documents)} documents {counts}, "
          f"{len(exam.qualifier)} in the qualifier, digest {exam.digest}")
    print(f"submissions close {rounds.utc(rnd.deadline)}; the exam opens {rounds.utc(rnd.opens)}")
    if without_ocr:
        print(f"warning: {without_ocr} documents have no OCR text; run scripts/preprocess_ocr.py on the pools first")
    if len(exam.documents) < contract.qualifier_documents:
        print(f"warning: a record needs {contract.qualifier_documents} shared documents; with {len(exam.documents)} "
              "in an exam no package can be proven better in a single round")
    return 0


if __name__ == "__main__":
    sys.exit(main())
