"""Pecunia miner: check, upload and commit a LoRA adapter for the current contract.

Miners train offline (training/train_lora.py is a reference) and submit the result:

  python neurons/miner.py check  ./adapter
  python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --netuid N \
      --wallet.name miner --wallet.hotkey default

submit checks the package, uploads it to a PRIVATE Hugging Face repo, commits
"<repo>@<revision>:<hash>" on chain, and only then makes the repo public, so nobody can copy the
weights and commit them first. Validators wait contract.publish_grace_blocks blocks after a
commitment before fetching it, so the repo must be public by then. Use a new repo for each
upload: publishing shows the repo's whole history, so uploads to an existing repo are refused.

The other commands run single steps: upload, then commit (which also publishes); publish on its
own, once the commitment is on chain; status shows this hotkey's commitment as validators see it;
evaluate scores an adapter locally on a public dev pool. commit --revision and publish first check
that the repo holds the weights the commitment names: a repo made public without a commitment that
names its weights is an adapter anyone can commit as theirs.
Hugging Face uses the HF_TOKEN environment variable or --hf-token.

With --contract contract-v2.json the same commands follow the round contract: submissions close once a
round, status shows the next deadline and (with --reports) what validators published about this hotkey,
and evaluate rehearses on a past exam (--exam <exams>/<round>) with the validators' scorer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runs from a checkout without installing

from pecunia import chain as chains, contract as contracts, rounds  # noqa: E402
from pecunia.adapter import AdapterError, check  # noqa: E402
from pecunia.commitment import SHA_CHARS, Submission  # noqa: E402
from pecunia.hub import HfHub, LocalHub  # noqa: E402


def upload(hub, adapter_dir: Path, repo: str) -> str:
    try:
        revision = hub.upload(adapter_dir, repo, private=True)
    except ValueError as exc:  # for example a repo that already exists
        sys.exit(str(exc))
    print(f"uploaded to {repo} (private), revision {revision}")
    return revision


def open_chain(args, contract, parser):
    if args.fake_chain:
        return chains.FakeChain(Path(args.fake_chain), hotkey=args.wallet_hotkey)
    netuid = args.netuid if args.netuid is not None else contract.netuid
    if netuid is None:
        parser.error("--netuid is required until contract.json names the subnet")
    return chains.BittensorChain(args.network or contract.network, netuid, args.wallet_name, args.wallet_hotkey,
                                 args.wallet_path, args.chain_endpoint)


def checked(adapter_dir: Path, contract) -> dict:
    try:
        summary = check(adapter_dir, contract)
    except AdapterError as exc:
        sys.exit(f"the adapter does not meet {contract.version}: {exc}")
    print(f"ok: rank {summary['rank']}, {summary['modules']} modules, {summary['bytes']:,} bytes, "
          f"sha256 {summary['sha256']}")
    return summary


def require_uploaded(hub, repo: str, revision: str, sha256: str) -> None:
    """Stop unless that revision of the repo holds exactly these weights. A commitment that names other weights is
    refused by validators, and the repo is made public right after it: the weights in it would then belong to
    whoever commits their real hash first."""
    try:
        found = hub.weights_sha256(repo, revision)
    except ValueError as exc:
        sys.exit(f"nothing was committed or made public: {exc}")
    if found != sha256:
        sys.exit(f"nothing was committed or made public: {repo}@{revision} holds other weights (sha256 {found}) than "
                 f"this folder ({sha256}). Name the folder that was uploaded, or upload this one to a new repo")


def require_committed(chain, hub, repo: str) -> None:
    """Stop unless this hotkey's commitment on chain names the repo and the weights in it. Until then a public
    repo is an adapter anyone can commit as theirs."""
    mine = [Submission.parse(c.data) for c in chain.commitments() if c.hotkey == chain.hotkey]
    named = next((s for s in mine if s is not None and s.repo == repo), None)
    if named is None:
        sys.exit(f"{repo} was not made public: this hotkey's commitment on chain does not name it. Commit first "
                 "(miner.py commit); a repo made public before its commitment can be committed by someone else")
    try:
        found = hub.weights_sha256(repo, named.revision)
    except ValueError as exc:
        sys.exit(f"{repo} was not made public: {exc}")
    if not named.matches(found, chain.hotkey):
        sys.exit(f"{repo} was not made public: the commitment on chain does not name the weights at revision "
                 f"{named.revision}. Commit them first (miner.py commit <adapter folder> --repo {repo} --revision {named.revision})")


def announce_round(chain, contract) -> None:
    """Under contract-v2, say which round a commitment made now takes part in."""
    if isinstance(contract, contracts.ContractV2):
        now = chain.time()
        rnd = rounds.upcoming(contract, now)
        print(f"it takes part from round {rnd.index}: submissions close {rounds.utc(rnd.deadline)}, in "
              f"{int(rnd.deadline - now) // 60} minutes, and the repo must be public before the exam opens at "
              f"{rounds.utc(rnd.opens)}")


def evaluate_on_exam(args, contract, parser) -> None:
    """contract-v2: run the base model and the adapter on a past exam, scored as validators score it."""
    from pecunia import exam as exams, scoring
    from pecunia.evaluation import check_versions, examine
    from pecunia.inference import VLLMEngine
    if not (args.exam and args.model_dir):
        parser.error("evaluate needs --exam (an exam folder, <exams>/<round>) and --model-dir")
    try:
        check_versions(contract)
        exam = exams.load(Path(args.exam), None, contract)
    except (ValueError, exams.ExamNotReady) as exc:
        parser.error(str(exc))
    checked(Path(args.adapter), contract)
    engine = VLLMEngine(contract, Path(args.model_dir))
    print(f"exam of round {exam.round}: {len(exam.documents)} documents, digest {exam.digest[:12]}")
    for label, adapter in (("base model", None), ("adapter", Path(args.adapter))):
        scored, cut_off = examine(engine, adapter, exam.documents, contract)
        scores = {d: r["score"] for d, r in scored.items()}
        rates = {name: scoring.exam_mean({d: r[name] for d, r in scored.items()}, exam.weights)
                 for name in ("straight_full", "straight_core")}
        parts = {name: s["score"] for name, s in scoring.slices_v2(exam.entries, scores, exam.part)["part"].items()}
        print(f"{label}: exam score {scoring.exam_mean(scores, exam.weights):.4f}; straight-through "
              f"{rates['straight_full']:.1%} full, {rates['straight_core']:.1%} core; by part "
              + json.dumps({k: round(v, 4) for k, v in parts.items()}) + f"; {cut_off} answers cut off")


def show_reports(folder: Path, hotkey: str) -> None:
    """What the published reports of the latest round say about this hotkey's package."""
    from statistics import fmean
    rounds_found = sorted(int(p.name) for p in folder.glob("*") if p.is_dir() and p.name.isdigit())
    if not rounds_found:
        print(f"no published reports in {folder}")
        return
    latest = rounds_found[-1]
    for path in sorted((folder / str(latest)).glob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            entry = report["entries"].get(hotkey)
            line = f"round {latest}, validator {report['validator']}: "
            if entry is None:
                line += "this hotkey did not take part"
            else:
                scores = report["scores"].get(entry["package"])
                outcome = report["outcomes"].get(entry["package"], {})
                if scores:
                    exam_score = outcome.get("score")  # the validator's own figure, weighted by exam part
                    line += (f"exam score {exam_score:.4f}" if type(exam_score) in (int, float)
                             else f"mean score {fmean(scores.values()):.4f}")  # a report without it: a plain mean
                    line += (f" on {len(scores)} documents"
                             + ("" if outcome.get("full", True) else " (stopped at the qualifier)"))
                else:
                    line += f"no score ({outcome.get('error') or 'not evaluated'})"
            strikes, until = report["strikes"].get(hotkey), report["cooldowns"].get(hotkey)
            if strikes:
                line += f"; strikes {strikes}"
            if until:
                line += f"; in cooldown until round {until}"
            print(line)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            print(f"{path}: not a readable report")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["check", "evaluate", "upload", "commit", "publish", "submit", "status"])
    parser.add_argument("adapter", nargs="?", help="adapter folder (PEFT save_pretrained output)")
    parser.add_argument("--repo", help="Hugging Face model repo, a new one per submission, e.g. you/pecunia-a1")
    parser.add_argument("--revision", help="commit: the Hugging Face revision to commit (default: upload now)")
    parser.add_argument("--contract", default=str(contracts.DEFAULT_PATH))
    parser.add_argument("--netuid", type=int, help="subnet id (default: the contract's)")
    parser.add_argument("--network", help="finney, test or local (default: the contract's)")
    parser.add_argument("--chain-endpoint", help="ws:// or wss:// address of a node of that network (default: the network's)")
    parser.add_argument("--wallet.name", dest="wallet_name", default="default")
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    parser.add_argument("--wallet.path", dest="wallet_path", default="~/.bittensor/wallets")
    parser.add_argument("--hf-token", help="Hugging Face write token (default: HF_TOKEN)")
    parser.add_argument("--benchmark", nargs="+", help="evaluate: manifest .jsonl files of a public dev pool")
    parser.add_argument("--exam", help="evaluate under contract-v2: the folder of a past exam, <exams>/<round>")
    parser.add_argument("--reports", help="status under contract-v2: a folder of published validator reports")
    parser.add_argument("--model-dir", help="evaluate: local copy of the contract's base model")
    parser.add_argument("--fake-chain", help="JSON file standing in for the chain")
    parser.add_argument("--local-hub", help="folder standing in for Hugging Face")
    args = parser.parse_args(argv)
    contract = contracts.load(args.contract)
    if args.command in {"check", "evaluate", "upload", "commit", "submit"} and not args.adapter:
        parser.error(f"{args.command} needs the adapter folder")
    if args.command in {"upload", "commit", "publish", "submit"} and not args.repo:
        parser.error(f"{args.command} needs --repo")
    if args.repo:
        try:  # the commitment must name the repo validly within 128 bytes: find out before uploading anything
            Submission(args.repo, "0" * 40, "0" * SHA_CHARS).encode()
        except ValueError as exc:
            parser.error(str(exc))
    hub = LocalHub(Path(args.local_hub)) if args.local_hub else HfHub(token=args.hf_token)

    if args.command == "check":
        checked(Path(args.adapter), contract)

    elif args.command == "evaluate" and isinstance(contract, contracts.ContractV2):
        evaluate_on_exam(args, contract, parser)

    elif args.command == "evaluate":
        from pecunia import benchmark
        from pecunia.evaluation import check_versions, evaluate
        from pecunia.inference import VLLMEngine
        if not (args.benchmark and args.model_dir):
            parser.error("evaluate needs --benchmark and --model-dir")
        try:
            check_versions(contract)
        except ValueError as exc:
            parser.error(str(exc))
        checked(Path(args.adapter), contract)
        pool = benchmark.load_pool(args.benchmark)
        if not pool:
            sys.exit("the benchmark has no annotated documents")
        missing, without = benchmark.inspect_pool(pool)
        if missing:
            sys.exit(f"{len(missing)} page or OCR files of the benchmark are missing, for example {missing[0]}")
        if without:
            print(f"warning: {without} of {len(pool)} documents have no OCR text; "
                  "run scripts/preprocess_ocr.py on the pool")
        engine = VLLMEngine(contract, Path(args.model_dir))
        for label, adapter in (("base model", None), ("adapter", Path(args.adapter))):
            # In round-sized chunks, each with a round's time budget, as validators run it.
            report = evaluate(engine, adapter, pool, contract, chunk=contract.documents_per_round)
            print(f"{label}: final {report['final_score']:.4f} on {len(pool)} documents  " + json.dumps(report["categories"]))

    elif args.command == "upload":
        checked(Path(args.adapter), contract)
        revision = upload(hub, Path(args.adapter), args.repo)
        print(f"next: miner.py commit {args.adapter} --repo {args.repo} --revision {revision}, then publish")

    elif args.command == "commit":
        summary = checked(Path(args.adapter), contract)
        chain = open_chain(args, contract, parser)
        if args.revision:  # uploaded earlier: it must be this folder that is there
            require_uploaded(hub, args.repo, args.revision.lower(), summary["sha256"])
        revision = args.revision or upload(hub, Path(args.adapter), args.repo)
        data = Submission.of(args.repo, revision, summary["sha256"], chain.hotkey).encode()
        chain.commit(data)
        print(f"committed {data}")
        hub.publish(args.repo)  # a committed repo left private scores nothing
        print(f"{args.repo} is public; validators read it after {contract.publish_grace_blocks} blocks")
        announce_round(chain, contract)

    elif args.command == "publish":
        require_committed(open_chain(args, contract, parser), hub, args.repo)
        hub.publish(args.repo)
        print(f"{args.repo} is public")

    elif args.command == "submit":
        summary = checked(Path(args.adapter), contract)
        chain = open_chain(args, contract, parser)
        revision = upload(hub, Path(args.adapter), args.repo)
        data = Submission.of(args.repo, revision, summary["sha256"], chain.hotkey).encode()
        chain.commit(data)
        print(f"committed {data}")
        hub.publish(args.repo)
        print(f"{args.repo} is public; validators fetch it after {contract.publish_grace_blocks} blocks")
        announce_round(chain, contract)

    elif args.command == "status":
        chain = open_chain(args, contract, parser)
        mine = [c for c in chain.commitments() if c.hotkey == chain.hotkey]
        if not mine:
            print("no commitment for this hotkey")
        for c in mine:
            submission = Submission.parse(c.data)
            print(f"block {c.block} ({chain.block() - c.block} blocks ago): {c.data}"
                  + ("" if submission else "  <- not a valid Pecunia commitment"))
            if submission and isinstance(contract, contracts.ContractV2):
                first = rounds.upcoming(contract, chain.timestamp(c.block))
                print(f"it takes part from round {first.index}, whose exam opens {rounds.utc(first.opens)}")
        if isinstance(contract, contracts.ContractV2):
            now = chain.time()
            rnd = rounds.upcoming(contract, now)
            print(f"next deadline: {rounds.utc(rnd.deadline)}, in {int(rnd.deadline - now) // 60} minutes (round "
                  f"{rnd.index})")
            if args.reports:
                show_reports(Path(args.reports), chain.hotkey)
    return 0


if __name__ == "__main__":
    sys.exit(main())
