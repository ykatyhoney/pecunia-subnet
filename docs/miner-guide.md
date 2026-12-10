# Miner guide

How to go from a checkout to a committed adapter. The rules the validator enforces are in [submission-contract.md](submission-contract.md). Scoring is in [scoring-specification.md](scoring-specification.md).

You train a LoRA adapter on invoices you collect and annotate yourself, check that the package matches the contract, and submit it. Validators score it on invoices you never see. You cannot change the prompt, the decoder, or the scorer. You compete on the data and on how you train.

There is no public training pool. The subnet's own data, the hidden benchmark, the invoice-v1 JSON Schema file and the scorer's `qc.py` (the `pecunia-datasets` repo) are private to the subnet owner and never published. You don't need them: everything in this guide runs without them, except `evaluate` (section 7). The output format you train for is the one in the prompt, [pecunia/prompt.py](../pecunia/prompt.py), and how it is scored is in [scoring-specification.md](scoring-specification.md).

On testnet the subnet is netuid 661: wherever this guide says `--netuid N`, use `--network test --netuid 661`.

This guide describes contract-v1 (`contract.json`). Training, checking and submitting are the same under contract-v2; add `--contract contract-v2.json` to the `miner.py` commands. What differs (a deadline once a round, the scorer, what earns and what is penalised, `evaluate` on a past exam) is in [rounds.md](rounds.md).

## 1. What you need

| Item | Need |
| --- | --- |
| Wallet | A Bittensor wallet whose hotkey is registered on the subnet |
| Hugging Face | An account and a write token. Put it in `HF_TOKEN`. `--hf-token` also works, but the token then appears in the process list |
| Chain machine | Linux or macOS. The Bittensor SDK has no Windows build, so `submit` cannot run on Windows |
| Training GPU | NVIDIA, about 40 GB for LoRA in bf16, or 24 GB with QLoRA |
| Data | Your own invoices: page images, their OCR, and an invoice-v1 annotation for each, laid out as in section 5. The hidden benchmark stays with the validator |

`contract.json` is the round contract. Read `base_model`, `base_revision`, `max_lora_rank`, and `netuid` from that file. The values below are contract-v1 as shipped in this repo; when the owner publishes a new contract, follow the new file.

## 2. Install

The training stack and the validator stack pin different torch and transformers versions. Use two virtual environments.

```bash
git clone <pecunia-subnet>
cd pecunia-subnet

python -m venv .venv-train
source .venv-train/bin/activate
pip install -e ".[train]"

python -m venv .venv-miner
source .venv-miner/bin/activate
pip install -e ".[miner]"             # chain and Hugging Face upload
```

Activate `.venv-train` for section 6, and `.venv-miner` for `check`, `submit`, and `status`. `check` has no GPU requirement and runs in the miner environment.

## 3. Wallet

`miner.py` reads the hotkey from `--wallet.name`, `--wallet.hotkey`, and `--wallet.path` (default `~/.bittensor/wallets`) and signs the commitment with that hotkey. Create the wallet and register the hotkey on the subnet with the Bittensor CLI that comes with `bittensor==11.3.0` before you commit.

The hotkey has to be registered for the commit, not for the upload. If `submit` uploads and then the chain rejects the commit because the hotkey is not registered, do not upload again. Register, then commit the revision you already uploaded (section 8).

## 4. Base model

Download the commit named by `base_revision`, with `--local-dir`, so the revision is recorded in the folder:

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
    --local-dir models/Qwen3-VL-8B-Instruct
```

`training/train_lora.py` and `miner.py evaluate` both refuse this folder when that recorded commit is different from the contract. A copy made some other way only produces a warning, and matching the pin is then up to you. Training on another checkpoint produces an adapter the validator will reject or score against the wrong model.

## 5. Training pool

You build the pool yourself. Which invoices you collect, how well you annotate them and how you vary them is most of the competition. Paths inside a manifest are relative to the pool root, which is two directories above the manifest (`pool/manifests/train.jsonl` → `pool/`).

```text
pool/
  manifests/train.jsonl
  pages/<document>_p1.png
  ocr/<document>_p1.json
  annotations/<document>.json
```

Each manifest line is one JSON object per document. The trainer reads these fields:

| Field | Meaning |
| --- | --- |
| `document_id` | Unique id of the document |
| `parent_document_id` | The document this one was made from (a scan or photo of a PDF, say), or `null` |
| `page_paths` | Page images, in page order |
| `ocr_paths` | One OCR file per page, same order (below) |
| `annotation_path` | The document's invoice-v1 annotation, or `null` for a document without one |

`load_pool` keeps lines that have an `annotation_path` and ignores the rest, but it still uses unannotated lines to follow a scan back to its original. Page images and OCR files must exist.

**Annotations** are one JSON object per document with exactly the fields of the prompt's skeleton (`SKELETON` in [pecunia/prompt.py](../pecunia/prompt.py)), following the rules in its `SYSTEM` text: only what the document prints, `null` for the rest, amounts as JSON numbers, rates as percentages, dates as `YYYY-MM-DD`, ISO currency and country codes. The annotation is the answer the model learns to give, so its mistakes become the adapter's.

**OCR** is the normalised PaddleOCR-VL JSON from [scripts/preprocess_ocr.py](../scripts/preprocess_ocr.py): `{"engine", "width", "height", "blocks": [{"label", "bbox", "text"}]}`. Run it on your pool with the model revisions pinned in that script; it fills in `ocr_paths`. Validators give the model OCR from the same script, run once by the subnet owner on the hidden documents. A document with an empty `ocr_paths` is trained as `(no OCR text available)`, which is not what evaluation will show. The training script warns when any document has no OCR, and stops if a listed page or OCR file is missing.

## 6. Train

[training/train_lora.py](../training/train_lora.py) is a working reference, not the whole competition. It builds every example with `pecunia.prompt.build` and `pecunia.prompt.load_image`, so the pixels and the OCR text match evaluation. Completions come from `pecunia.prompt.ground_truth_json`: compact JSON in the prompt skeleton's field order, with amounts written as exact JSON numbers. Do not pass ground-truth `Decimal` values through `float`. `Decimal("19.99")` becomes `19.989999999999998`, and the model learns the wrong amount.

```bash
source .venv-train/bin/activate
python training/train_lora.py \
    --pool <train pool>/manifests/train.jsonl \
    --model-dir models/Qwen3-VL-8B-Instruct \
    --out ./adapter \
    --rank 16 --epochs 2 --learning-rate 1e-4 --accumulation 8
```

Add `--qlora` to load the base model in 4-bit NF4. The vision tower and `lm_head` stay in bf16, which is how validators run them. LoRA is applied only to the language-model projections named by `lora_module_pattern`. Rank must be from 1 to `max_lora_rank` (64). Alpha is `2 * rank`. Warmup is 3% of steps.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--pool` | required | One or more manifest `.jsonl` files |
| `--model-dir` | required | Local copy of the pinned base model |
| `--out` | `adapter` | Empty folder for the package. A non-empty folder is refused |
| `--qlora` | off | 4-bit base model, about 24 GB instead of 40 GB |
| `--rank` | 16 | LoRA rank |
| `--epochs` | 2 | Passes over the pool |
| `--learning-rate` | `1e-4` | Peak learning rate |
| `--accumulation` | 8 | Gradient accumulation steps. The batch size is 1 |
| `--seed` | a new one each run | Seed of the adapter's first weights and of training, printed at the start |
| `--contract` | `contract.json` | Round contract |

Before training, the script checks the base-model revision, refuses missing page or OCR files, and counts modules that match the contract (7 projections times `num_layers`, 252 for this model). After training it writes the adapter, deletes any extra file PEFT left in `--out`, and runs the same package check as `miner.py check`. Resized pages are cached in `<out>-pages/` next to the adapter, and checkpoints in `<out>-checkpoints/`. Neither directory is part of the submission.

Where you compete, once this contract is held fixed: which documents you train on, curriculum, augmentation, hard-example mining, rank, alpha, and the learning schedule. If you replace the reference script, keep `prompt.build`, `prompt.load_image`, `prompt.ground_truth_json`, and the contract's module pattern. Anything else changes the inputs the validator will show the adapter. Seed each run yourself, with a seed of your own: adapters trained from one seed start from the same weights, and validators compare weights to find copies (section 10).

## 7. Check and evaluate

```bash
source .venv-miner/bin/activate
python neurons/miner.py check ./adapter
```

`check` is what validators run after download. It prints rank, module count, size, and the sha256 of `adapter_model.safetensors`. It refuses extra files, a rank above the contract, tensors that are not language-model LoRA A/B weights, shapes that do not fit `module_shapes`, and weights that are NaN or infinite.

`miner.py evaluate` runs the validator's engine and scorer, which need the private schema and `qc.py`, so it stops on a miner's machine with `pecunia-datasets not found`. Measure your adapter on invoices you held out of training, against [scoring-specification.md](scoring-specification.md). The score-v1 categories are line items (0.30), header (0.20), VAT (0.15), math (0.15), generalization (0.10), JSON validity (0.05), and speed (0.05). To be paid in a round you must beat the base model, and every earlier submission, by more than `first_mover_margin` (0.015), on the hidden benchmark.

## 8. Submit

```bash
source .venv-miner/bin/activate
export HF_TOKEN=hf_...          # a write token
python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --netuid N \
    --wallet.name miner --wallet.hotkey default
```

`submit` does four things, in this order:

1. Checks the package, and that `<repo>@<revision>:<hash>` is a valid commitment and fits in 128 bytes.
2. Uploads the package to a new **private** Hugging Face model repo and prints the revision (the upload's commit).
3. Commits `<repo>@<revision>:<hash>` on chain. The hash is bound to your hotkey, so nobody can replay the string from their own hotkey.
4. Makes the repo public.

Validators read it once it is `publish_grace_blocks` (25) blocks old. They read commitments at the start of every pass and again after every evaluation. To use your own node, add `--chain-endpoint ws://<node>:9944`.

To run the steps one at a time: `upload`, then `commit --revision <revision>` (commit also publishes), then `publish` if you still need it. `commit --revision` first checks that the revision holds exactly the weights in the folder you name, and `publish` that your commitment on chain names the repo and the weights in it. Otherwise they stop without making anything public: a public repo whose weights your commitment does not name is an adapter anyone can commit as theirs.

**Use a new repo for every upload** (`you/pecunia-a1`, `you/pecunia-a2`, …). Publishing reveals the repo's whole history, so an adapter you uploaded and never committed would become public too. `submit` and `upload` refuse a repo that already exists.

If a step fails after the upload:

| What succeeded | What to run |
| --- | --- |
| Upload, then the commit failed | `python neurons/miner.py commit ./adapter --repo you/pecunia-a1 --revision <revision> --netuid N --wallet.name miner --wallet.hotkey default` |
| Commit, then making the repo public failed | `python neurons/miner.py publish --repo you/pecunia-a1 --netuid N --wallet.name miner --wallet.hotkey default` |

Do this straight away. A private repo is tried again at the start of each validator pass, and the submission ranks from the block it is first read. The weights still count as yours from the commitment block, so an exact copy made meanwhile is neither paid nor ranked ahead of you, and an altered one is refused once your package is downloaded. Uploading the same folder again needs a new repo name.

## 9. See your submission

```bash
python neurons/miner.py status --netuid N --wallet.name miner --wallet.hotkey default
```

This prints the commitment validators see for this hotkey, and how many blocks ago it was made. `not a valid Pecunia commitment` means the chain text is not `<repo>@<40-hex>:<32-hex>`.

## 10. Rules worth knowing

- **One active submission per hotkey:** your latest commitment.
- **At most three evaluations per hotkey per round** (`max_evaluations_per_hotkey`). Once read, a fourth commitment replaces your third and usually waits for the next round; until then your hotkey earns only through its ghosts. If another hotkey commits a copy of the same package, that copy's evaluation scores yours too. Its weights are still yours: validators note who committed them first.
- **Registered again? Commit again.** Validators ignore a commitment made before your hotkey's current registration.
- **Commit only new adapters.** Re-committing resets your block on chain. Validators remember the first block they saw your (hotkey, package) pair, but a validator that never saw the earlier commitment ranks you by the new block. Changing only `adapter_config.json` (say `lora_alpha`) makes a new package, ranked by its own block.
- **Replacing a record does not forfeit it at once.** While another miner holds a submission committed during its time, your replaced record stays in the ranking as a ghost and keeps earning for you; your new submission is then paid only for what it adds on top. Committing the record's package again makes it current again, at its first block.
- **Dropping a package forgets its block.** A package you replace (and that is not kept as a ghost) ranks at its new block if you commit it again later.
- **Keep your repos public and intact,** including those of replaced submissions. Don't delete them or rewrite their history: validators fetch your revisions every round, and a ghost whose repo cannot be read scores nothing that round.
- **Keep the repo id short.** The commitment must fit 128 bytes, which leaves about 54 characters for the repo id. Each half is a Hugging Face name: it starts and ends with a letter or digit, and it contains no `--`, `..`, or `.git` ending.
- **To earn,** beat the base model and every earlier submission by more than the margin (0.015). You are paid in proportion to how much you raised the best score. A copy of someone else's weights is not paid. An altered copy (re-saved, rescaled, with noise added, or mixed with other packages) is refused before it is evaluated and scores nothing; building on your own earlier packages is fine.
- **Mind the time budgets.** A batch of documents may take 30 s (`max_seconds_per_document`) per document in it, and all of an adapter's documents 1,800 s (`max_seconds_per_evaluation`). An adapter that rambles uses up its batch's time, and documents still running or not yet started when a budget runs out score nothing.

## Troubleshooting

| Message | Meaning |
| --- | --- |
| `the adapter does not meet contract-v1: …` | The package breaks a rule. The message lists up to 20 problems; a missing, extra or oversized file is reported on its own |
| `… the base model needs [r, in] and [out, r]` | A LoRA tensor's shape does not fit the base model: the adapter was trained for another model |
| `holds … at …, but the contract pins …` | `--model-dir` is a different commit from `base_revision`. Download the pinned revision with `hf download --revision` |
| `no module of … matches the contract's lora_module_pattern` | The folder is not the pinned Qwen3-VL checkpoint, so LoRA would attach to nothing |
| `the pattern matched N modules; the contract's model has 252` | Some language-model projections were not found. Training still starts; check that this is the right model |
| `is not empty. Use a new folder` | Pick a new `--out`. The script will not mix two packages |
| `page or OCR files of the pool are missing` | A manifest path does not exist on disk. Fix the pool before training |
| `documents have no OCR text` | Those examples are trained without the OCR text validators will provide. Run `scripts/preprocess_ocr.py` on the pool |
| `use a shorter Hugging Face repo name` | The commitment would be longer than 128 bytes |
| `not a valid commitment: …` | The repo id breaks Hugging Face's rules: for example `--`, `..`, or a `.git` ending |
| `… already exists. Use a new repo for each upload …` | Upload to a new repo |
| `ChainError: Account is not allowed to make commitments to the chain` | The hotkey is not registered on the subnet. The adapter is uploaded already: commit it with `commit --revision` once registered |
| `ChainError: Space Limit Exceeded for the current interval` | Too many commitments this epoch (each takes at least 100 of 3,100 bytes: 24 to 31 per hotkey). Commit the uploaded revision with `commit --revision` in the next epoch |
| `pecunia-datasets not found` | You ran `evaluate`, which needs the subnet owner's private scorer files. Miners cannot run it (section 7) |
