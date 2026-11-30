"""Commit the digest of a round's exam on chain from the subnet owner's hotkey (contract-v2, exam_anchor "owner").

Validators evaluate only the exam whose digest the owner's hotkey had committed when the round's submissions
closed. Anyone who can write to the folder validators read exams from, or to a copy of it on its way to them,
could otherwise swap the exam. Run this once the exam is packed (scripts/make_exam.py) and before the deadline:

  python scripts/commit_exam.py --exam /data/exams/20778 --netuid N --wallet.name owner --wallet.hotkey default

A hotkey holds one commitment, and the owner's validator commits its report hashes from the same hotkey. This
refuses to commit while a report hash of this hotkey still has to stand (until that round's report time), and
after the round's deadline, when the commitment would no longer count. Commit after the owner's validator has
reported the round before, and before the deadline of the round the exam is for.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runs from a checkout without installing

from pecunia import chain as chains, contract as contracts, exam as exams, report as reports, rounds  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exam", required=True, help="the exam folder, <exams>/<round>")
    parser.add_argument("--contract", default=str(contracts.V2_PATH))
    parser.add_argument("--netuid", type=int, help="subnet id (default: the contract's)")
    parser.add_argument("--network", help="finney, test or local (default: the contract's)")
    parser.add_argument("--chain-endpoint", help="ws:// or wss:// address of a node of that network")
    parser.add_argument("--wallet.name", dest="wallet_name", default="default")
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    parser.add_argument("--wallet.path", dest="wallet_path", default="~/.bittensor/wallets")
    parser.add_argument("--fake-chain", help="JSON file standing in for the chain")
    args = parser.parse_args(argv)

    contract = contracts.load(args.contract)
    if not isinstance(contract, contracts.ContractV2):
        parser.error(f"{args.contract} is {contract.version}; exams belong to contract-v2")
    try:
        exam = exams.load(Path(args.exam), None, contract)
    except (exams.ExamNotReady, exams.ExamError) as exc:
        sys.exit(f"the exam cannot be committed: {exc}")
    if args.fake_chain:
        chain = chains.FakeChain(Path(args.fake_chain), hotkey=args.wallet_hotkey)
    else:
        netuid = args.netuid if args.netuid is not None else contract.netuid
        if netuid is None:
            parser.error("--netuid is required until the contract names the subnet")
        chain = chains.BittensorChain(args.network or contract.network, netuid, args.wallet_name, args.wallet_hotkey,
                                      args.wallet_path, args.chain_endpoint)

    owner_uid = chain.owner_uid()
    me = next((n for n in chain.neurons() if n.hotkey == chain.hotkey), None)
    if me is None or me.uid != owner_uid:
        sys.exit(f"{chain.hotkey} is not the subnet owner's hotkey: validators only take the exam the owner names")
    now, rnd = chain.time(), rounds.at(contract, exam.round)
    if now > rnd.deadline:
        sys.exit(f"round {exam.round}'s submissions closed at {rounds.utc(rnd.deadline)}: an exam committed now "
                 "does not count for it")
    current = next((c for c in chain.commitments() if c.hotkey == chain.hotkey), None)
    named = reports.parse_commitment(current.data) if current is not None else None
    if named is not None and now <= rounds.at(contract, named[0]).report:
        sys.exit(f"this hotkey's commitment is the report hash of round {named[0]}, which must stand until "
                 f"{rounds.utc(rounds.at(contract, named[0]).report)}: commit the exam after that")
    text = exams.commitment(exam.round, exam.digest)
    chain.commit(text)
    print(f"committed {text}")
    print(f"validators evaluate round {exam.round} on this exam only if it is still this hotkey's commitment at "
          f"{rounds.utc(rnd.deadline)}: commit nothing else from it before then")
    return 0


if __name__ == "__main__":
    sys.exit(main())
