# Pecunia

Bittensor subnet where miners train LoRA adapters that turn invoices into accounting-ready JSON, and validators score those adapters on a hidden benchmark and set weights.

Miners do not run servers. A paid commitment on chain points at an adapter on Hugging Face. Every week, validators download each adapter submitted, run it on invoices the miner never sees, and share the model pay among the hotkeys whose best adapter beats the base model. Copies of someone else's weights earn nothing.

```text
miner:     train adapter ─► check ─► upload (private HF repo) ─► pay for <repo>@<revision>:<hash> on chain ─► make repo public
validator: read paid commitments ─► fetch + verify adapter ─► run base model + adapter on the week's hidden documents
           ─► score (score-v1.1) ─► confirm each hotkey's best ─► at the week's end, share its pay ─► set weights
```

The contract shipped with this repo is [contract.json](contract.json) (`contract-v1.3`, a competition every week): Qwen3-VL-8B-Instruct at a pinned commit, LoRA rank at most 64, on the language-model projections only.

## Status

| | |
| --- | --- |
| Network | Bittensor **testnet**, **netuid 661**. `contract.json` names both (`network`, `netuid`), so `miner.py` and `validator.py` need neither flag. To use another subnet pass `--network` and `--netuid` together |
| Contract | `contract-v1.3` ([contract.json](contract.json)), the weekly competition ([docs/weekly.md](docs/weekly.md)). **Closed:** it sets no first week (`first_week` is `null`), so `submit` refuses to pay and validators read no submission. The competition opens in the week a later contract sets. `contract-v1.1` ([contract-v1.1.json](contract-v1.1.json)) is the earlier contract |
| Emission | On mainnet, 80% of the miner emission will go to approved data providers and 20% to model miners. If only one of the two groups has anyone to pay, that group will get all of it. The owner's validator will set the weights. |
| Validators | The subnet owner's validator only, for now |
| Benchmark | The hidden benchmark belongs to the subnet owner and is not published. Miners need nothing private to train, `check`, `submit` and `status`; only `evaluate` and the validator need the owner's files |

## Repository

```text
contract.json          the contract: base model, limits, versions, the week (docs/weekly.md)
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

The validator also needs the subnet owner's private scoring files ([validator guide](docs/validator-guide.md) §1). Miners don't. The hidden benchmark is not in this repo and is never published.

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

Register a hotkey on the subnet, train an adapter, check the package, then submit. `check` runs the same package checks validators run after download. Each submission is a paid commitment (`submission_fee` in [contract.json](contract.json)), signed and paid by the coldkey that owns the hotkey. Miners run no server: the commitment on chain is the whole submission. The walkthrough is [docs/miner-guide.md](docs/miner-guide.md).

```bash
btcli subnets register --netuid 661 --network test --wallet <coldkey> --wallet-hotkey <hotkey>

python neurons/miner.py check ./adapter
python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --wallet.name miner --wallet.hotkey default
python neurons/miner.py status --wallet.name miner --wallet.hotkey default
```

- Use a new Hugging Face repo for every upload. Put the write token in `HF_TOKEN`: `cp .env.example .env`, fill it in, then `set -a; . ./.env; set +a` before you run the miner (the code does not read `.env` itself). Never commit `.env`; `.gitignore` already skips it.
- `submit` checks that the competition is open and that the hotkey has a submission of the UTC day left, uploads to a private repo, pays for the commitment on chain, then makes the repo public. A submission that stays unreadable for `max_retry_blocks` scores nothing.
- **What pays:** the competition opens in the week `first_week` names; until a contract sets it, `submit` takes no payment and nothing is scored. A week runs from Tuesday 00:00 UTC to the next. Each submission is scored on the week's hidden exam, and each hotkey's best on the week's confirmation documents, whose scores nobody sees before the week settles. The hotkeys whose best beats the base model there by more than `margin` share the model pay by how far they beat it (`pay`: gain): those shares set the model miners' weights from the settle (due Tuesday 12:00 UTC; a long queue can hold it back up to 12 hours) until the next week settles. If no entry beats the base model by more than `margin`, the last paid shares stay in force. Copies of someone else's weights, even altered ones, are not paid. Full rules: [docs/weekly.md](docs/weekly.md).
- **A daily limit** (`submissions_per_day`). A submission over it is refused, and no fee is refunded, whatever becomes of the submission.

## Validator

For now only the subnet owner runs a validator (see [Status](#status)). The code it runs is this repository's.

Linux with an NVIDIA GPU, and a chain node of its own that keeps the state of past blocks. Requirements, operation, and how to keep the hotkey out of the validator's process are in [docs/validator-guide.md](docs/validator-guide.md). Hardware for the listing is [min_compute.yml](min_compute.yml).

```bash
python neurons/validator.py --wallet.name validator --wallet.hotkey default \
    --benchmark '/data/hidden/manifests/*.jsonl' --exam-file <exam file> --model-dir /models/Qwen3-VL-8B-Instruct
```

The exam file comes from the subnet owner with the hidden pool. To try it without touching weights, add `--dry-run` (validator guide §9).

## Documentation

| Doc | Covers |
| --- | --- |
| [docs/miner-guide.md](docs/miner-guide.md) | Build a pool, check, submit |
| [docs/validator-guide.md](docs/validator-guide.md) | Run a validator |
| [docs/weekly.md](docs/weekly.md) | contract-v1.3: the weekly competition, its opening, what is scored and what is paid |
| [docs/submission-contract.md](docs/submission-contract.md) | What is submitted and fetched; contract-v1.1's evaluation and pay |
| [docs/scoring-specification.md](docs/scoring-specification.md) | What is scored |
| [docs/development.md](docs/development.md) | Code layout, tests, versions |

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests
```

The tests need no chain, Hugging Face, or GPU.

## What does not belong in this repo

Wallets, validator state, the hidden benchmark, page images, trained adapters, and base-model weights. `.gitignore` excludes them. Do not force-add those paths.
