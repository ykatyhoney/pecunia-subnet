# Pecunia

Bittensor subnet where miners train LoRA adapters that turn invoices into accounting-ready JSON, and validators score those adapters on a hidden benchmark and set weights.

Miners do not run servers. A paid commitment on chain points at an adapter on Hugging Face. Every week, validators download each adapter submitted, run it on invoices the miner never sees, and share the week's pay among the hotkeys whose best adapter beats the base model. Copies of someone else's weights earn nothing.

```text
miner:     train adapter ─► check ─► upload (private HF repo) ─► pay for <repo>@<revision>:<hash> on chain ─► make repo public
validator: read paid commitments ─► fetch + verify adapter ─► run base model + adapter on the week's hidden documents
           ─► score (score-v1.1) ─► confirm each hotkey's best ─► at the week's end, share its pay ─► set weights
```

The contract shipped with this repo is [contract.json](contract.json) (`contract-v1.3`, a competition every week): Qwen3-VL-8B-Instruct at a pinned commit, LoRA rank at most 64, on the language-model projections only.

## Status

| | |
| --- | --- |
| Network | Bittensor **testnet**, **netuid 661**. `contract.json` names both (`network`, `netuid`), so `miner.py` and `validator.py` need neither flag. To use another subnet pass `--network` and `--netuid` together: either one alone must repeat the contract's |
| Contract | `contract-v1.3` ([contract.json](contract.json)), the weekly competition ([docs/weekly.md](docs/weekly.md)). **Closed:** it sets no first week (`first_week` is `null`), so `submit` refuses to pay and validators read no submission. The competition opens in the week a later contract sets. `contract-v1.1` ([contract-v1.1.json](contract-v1.1.json)) is the earlier contract |
| Validators | The subnet owner's validator only. The hidden benchmark cannot yet be shared with other validators without leaking it ([docs/submission-contract.md](docs/submission-contract.md) §8), so outside validators are not supported for now |
| Data | **Private, and staying that way.** The subnet's datasets and the hidden benchmark belong to the subnet owner and are not published. There is no public training pool: miners collect and annotate their own invoices. Miners need nothing private: training, `check`, `submit` and `status` run without it; only `evaluate` and the validator need the owner's files |

## Two contracts

The contract file a miner or validator is started with decides how the subnet runs. The adapter package, the commitment text and the prompt are the same under both.

| | [contract.json](contract.json) (`contract-v1.3`) | [contract-v1.1.json](contract-v1.1.json) (`contract-v1.1`) |
| --- | --- | --- |
| Documents | A weekly exam from a hidden benchmark on one validator's disk, and as many more to confirm each hotkey's best | A hidden benchmark on one validator's disk |
| Rounds | A week, from Tuesday 00:00 UTC | Counted in blocks |
| Submissions | Paid: 0.15 TAO each, at most 3 per hotkey per UTC day, from the contract's first week | Free: a hotkey's latest commitment |
| Paid for | A hotkey's best submission of the week, by its gain over the base model, if that beats a fixed margin | Beating everything earlier by a fixed margin |
| Penalties | A bad submission scores nothing; no fee is refunded | A bad package scores nothing for the round |
| Validators | One | One |
| Described in | [docs/weekly.md](docs/weekly.md) | [docs/submission-contract.md](docs/submission-contract.md) §5 and §6 |

## Repository

```text
contract.json          the contract: base model, limits, versions, fees, the week (docs/weekly.md)
contract-v1.1.json     the earlier contract
min_compute.yml        hardware for the subnet listing
neurons/miner.py       check, evaluate, upload, commit, publish, status
neurons/validator.py   score committed adapters and set weights
neurons/signer.py      holds the validator's hotkey in a process of its own (docs/validator-guide.md §8)
requirements/          hash-pinned dependency locks for validators and miners
pecunia/               the subnet library
docs/                  miner guide, validator guide, and the specifications
tests/                 miner and validator, against stand-ins for the chain, the Hub, and vLLM
```

The validator also needs the subnet owner's private scoring files, the invoice-v1 schema and its checks ([validator guide](docs/validator-guide.md) §1). Miners don't. The hidden benchmark is not in this repo and is never published: its documents, answers, per-document scores and composition stay with the validator.

## Install

Needs Python 3.11 or newer (the hash-pinned locks are resolved for 3.12). The chain SDK has no Windows build. vLLM runs on Linux with an NVIDIA GPU. Mining and validating each get their own virtual environment.

```bash
git clone <this-repo> pecunia-subnet
cd pecunia-subnet

python -m venv .venv-miner && source .venv-miner/bin/activate
pip install --require-hashes -r requirements/miner.lock && pip install --no-deps -e .

python -m venv .venv-validator && source .venv-validator/bin/activate
pip install --require-hashes -r requirements/validator.lock && pip install --no-deps -e .
```

## Miner

Register a hotkey on the subnet, train an adapter with tools of your own on invoices you collect and annotate yourself, check the package, then submit. `check` runs the same package checks validators run after download. Each submission is a paid commitment: 0.15 TAO, signed and paid by the coldkey that owns the hotkey. Miners run no server: the commitment on chain is the whole submission. The full walkthrough, including the pool layout and annotation format your data must follow, is [docs/miner-guide.md](docs/miner-guide.md) (§5).

```bash
btcli subnets register --netuid 661 --network test --wallet <coldkey> --wallet-hotkey <hotkey>

python neurons/miner.py check ./adapter
python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --wallet.name miner --wallet.hotkey default
python neurons/miner.py status --wallet.name miner --wallet.hotkey default
```

- Use a new Hugging Face repo for every upload. Put the write token in `HF_TOKEN`.
- `submit` checks that the competition is open and that the hotkey has a submission of the UTC day left, uploads to a private repo, pays for the commitment on chain, then makes the repo public. Validators read it `publish_grace_blocks` (25 blocks, about 5 minutes) after the commitment; one that stays unreadable for `max_retry_blocks` (about two hours) scores nothing.
- **What pays:** the competition opens in the week `first_week` names; until a contract sets it, nothing is paid for. A week runs from Tuesday 00:00 UTC to the next. Each submission is scored on the week's hidden exam, and each hotkey's best so far on the week's confirmation documents, whose scores nobody sees before the week settles. The hotkeys whose best beats the base model there by more than `margin` (0.015) share the week's pay in proportion to how far they beat it: those shares are the weights from the settle (by Tuesday 12:00 UTC) until the next week settles. If nobody beats the base model, the last paid weights stay in force; with none, the validator sets no weights. No weight is ever set on the subnet owner's uids. Copies of someone else's weights, even nudged ones, are not paid. Full rules: [docs/weekly.md](docs/weekly.md).
- **At most 3 submissions per hotkey per UTC day** (`submissions_per_day`). A 4th is refused, and no fee is refunded, whatever becomes of the submission.

## Validator

For now only the subnet owner runs a validator (see [Status](#status)). The code it runs is this repository's.

Linux, NVIDIA GPU, compute capability 8.0 or newer. 40 GB is comfortable; 24 GB is tight. A validator needs a chain node of its own that keeps the state of past blocks: an archive node. Details, the hidden pool, how to operate it, and how to keep the hotkey out of the validator's process are in [docs/validator-guide.md](docs/validator-guide.md). Hardware for the listing is [min_compute.yml](min_compute.yml).

```bash
python neurons/validator.py --wallet.name validator --wallet.hotkey default \
    --benchmark '/data/hidden/manifests/*.jsonl' --exam-file <exam file> --model-dir /models/Qwen3-VL-8B-Instruct
```

The exam file comes from the subnet owner with the hidden pool. To try it without a GPU or touching weights, add `--dry-run --echo-engine` (validator guide, dry runs).

## Documentation

| Doc | Covers |
| --- | --- |
| [docs/miner-guide.md](docs/miner-guide.md) | Build a pool, check, submit |
| [docs/validator-guide.md](docs/validator-guide.md) | Run a validator |
| [docs/weekly.md](docs/weekly.md) | contract-v1.3: the weekly competition, its opening, its fees, what is scored and what is paid |
| [docs/submission-contract.md](docs/submission-contract.md) | What is submitted and fetched; contract-v1.1's evaluation and pay |
| [docs/scoring-specification.md](docs/scoring-specification.md) | What is scored |
| [docs/development.md](docs/development.md) | Code layout, tests, versions |

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests
```

The tests use `pecunia-datasets` next to this repo, or where `PECUNIA_DATASETS` points. If neither exists they run against the stand-in in [tests/standin/](tests/standin/pecunia-datasets/README.md), which exists for the tests only; the test header says which was used. They do not need a chain, Hugging Face, or a GPU.

## What does not belong in this repo

Wallets, validator state, the hidden benchmark, page images, trained adapters, and base-model weights. `.gitignore` excludes them. Do not force-add those paths.
