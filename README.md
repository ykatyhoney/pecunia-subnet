# Pecunia

Bittensor subnet where miners train LoRA adapters that turn invoices into accounting-ready JSON, and validators score those adapters on a hidden benchmark and set weights.

Miners do not run servers. A commitment on chain points at an adapter on Hugging Face. Validators download that adapter, run it on invoices the miner never sees, and pay a new record only for the score it adds. Copies of someone else's weights earn nothing.

```text
miner:     train adapter ─► check ─► upload (private HF repo) ─► commit <repo>@<revision>:<hash> on chain ─► make repo public
validator: read commitments ─► fetch + verify adapter ─► run base model + adapter on the round's hidden documents
           ─► score (score-v1) ─► pay each new record for its improvement ─► set weights
```

The round contract shipped with this repo is [contract.json](contract.json) (`contract-v1`): Qwen3-VL-8B-Instruct at a pinned commit, LoRA rank at most 64, on the language-model projections only.

## Two contracts

The repo holds two ways to run the subnet, and the contract file a miner or validator is started with decides which. The adapter package, the commitment and the prompt are the same in both.

| | [contract.json](contract.json) (`contract-v1`) | [contract-v2.json](contract-v2.json) (`contract-v2`) |
| --- | --- | --- |
| Documents | A hidden benchmark on one validator's disk | A public exam per round, opened after the submission deadline |
| Rounds | Counted in blocks | On the clock: one deadline a round |
| Paid for | Beating everything earlier by a fixed margin | A gain proven on the documents of several rounds |
| Penalties | A bad package scores nothing for the round | Also strikes and cooldowns for faults that waste validators' work |
| Validators | One | Any number; weights come from the median of their published reports |
| Described in | The guides and specifications below | [docs/rounds.md](docs/rounds.md) |

contract-v2 needs exams, and producing and publishing them is not built yet ([docs/rounds.md](docs/rounds.md) §9). Until then it runs on exams packed from existing pools with [scripts/make_exam.py](scripts/make_exam.py).

## Repository

```text
contract.json          round contract (base model, limits, versions)
contract-v2.json       round contract for exam rounds (docs/rounds.md)
min_compute.yml        hardware for the subnet listing
neurons/miner.py       check, evaluate, upload, commit, publish, status
neurons/validator.py   score committed adapters and set weights
neurons/signer.py      holds the validator's hotkey in a process of its own (docs/validator-guide.md §8)
requirements/          hash-pinned dependency locks for validators and miners
pecunia/               the subnet library
training/train_lora.py reference LoRA / QLoRA trainer
scripts/               pool-owner OCR preprocessing; packing and committing an exam
docs/                  miner guide, validator guide, and the specifications
tests/                 miner and validator, against stand-ins for the chain, the Hub, and vLLM
```

Clone this repo next to `pecunia-datasets` (the invoice-v1 schema and `qc.py`). The folder name does not matter. The hidden benchmark is not in this repo. Validators receive it from the subnet owner and keep it off the machine's public disks.

```text
<workspace>/pecunia-subnet/      this repo
<workspace>/pecunia-datasets/    schema and qc.py
```

## Install

Needs Python 3.11 or newer (the hash-pinned locks are resolved for 3.12). The chain SDK has no Windows build. vLLM runs on Linux with an NVIDIA GPU. Training pins different torch and transformers versions than vLLM, so training, mining and validating each get their own virtual environment.

```bash
git clone <this-repo> pecunia-subnet
git clone <pecunia-datasets>          # side by side
cd pecunia-subnet

python -m venv .venv-train && source .venv-train/bin/activate
pip install -e ".[train]"

python -m venv .venv-miner && source .venv-miner/bin/activate
pip install --require-hashes -r requirements/miner.lock && pip install --no-deps -e .

python -m venv .venv-validator && source .venv-validator/bin/activate
pip install --require-hashes -r requirements/validator.lock && pip install --no-deps -e .
```

## Miner

Train on the public pool, check the package, then submit. The full walkthrough is [docs/miner-guide.md](docs/miner-guide.md).

```bash
python training/train_lora.py --pool <pool>/manifests/train.jsonl \
    --model-dir models/Qwen3-VL-8B-Instruct --out ./adapter
python neurons/miner.py check ./adapter
python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --netuid N \
    --wallet.name miner --wallet.hotkey default
```

Use a new Hugging Face repo for every upload. Put the write token in `HF_TOKEN`.

## Validator

Linux, NVIDIA GPU, compute capability 8.0 or newer. 40 GB is comfortable; 24 GB is tight. Details, the hidden pool, how to operate it, and how to keep the hotkey out of the validator's process are in [docs/validator-guide.md](docs/validator-guide.md). Hardware for the listing is [min_compute.yml](min_compute.yml).

```bash
python neurons/validator.py --netuid N --wallet.name validator --wallet.hotkey default \
    --benchmark /data/hidden/manifests/*.jsonl --model-dir /models/Qwen3-VL-8B-Instruct
```

## Documentation

| Doc | Covers |
| --- | --- |
| [docs/miner-guide.md](docs/miner-guide.md) | Train, check, submit |
| [docs/validator-guide.md](docs/validator-guide.md) | Run a validator |
| [docs/submission-contract.md](docs/submission-contract.md) | What is submitted, fetched, and paid |
| [docs/scoring-specification.md](docs/scoring-specification.md) | score-v1 |
| [docs/rounds.md](docs/rounds.md) | contract-v2: rounds, exams, score-v2, weights, penalties, reports |
| [docs/development.md](docs/development.md) | Code layout, tests, versions |

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests
```

The tests use `pecunia-datasets` next to this repo, or where `PECUNIA_DATASETS` points. If neither exists they run against the stand-in in [tests/standin/](tests/standin/pecunia-datasets/README.md), a small reconstruction of the schema and `qc.py`; the test header says which was used. They do not need a chain, Hugging Face, or a GPU.

## What does not belong in this repo

Wallets, validator state, the hidden benchmark, page images, trained adapters, and base-model weights. `.gitignore` excludes them. Do not force-add those paths.
