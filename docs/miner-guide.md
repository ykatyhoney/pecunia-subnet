# Miner guide

How to go from a checkout to a submitted adapter. The rules the validator enforces are in [weekly.md](weekly.md) and [submission-contract.md](submission-contract.md). Scoring is in [scoring-specification.md](scoring-specification.md).

You train a LoRA adapter on invoices you collect and annotate yourself, check that the package matches the contract, and submit it. Validators score it on invoices you never see. You cannot change the prompt, the decoder, or the scorer. You compete on the data and on how you train.

There is no public training pool. The subnet's own data, the hidden benchmark, the invoice-v1 JSON Schema file and the scorer's `qc.py` (the `pecunia-datasets` repo) are private to the subnet owner and never published. You don't need them: everything in this guide runs without them, except `evaluate` (section 7). The output format you train for is the one in the prompt, [pecunia/prompt.py](../pecunia/prompt.py), and how it is scored is in [scoring-specification.md](scoring-specification.md).

On testnet the subnet is netuid 661: wherever this guide says `--netuid N`, use `--network test --netuid 661`.

This guide describes contract-v1.2 (`contract.json`): a competition every week, entered by paid submissions. How a week runs, how a submission is scored and what is paid are in [weekly.md](weekly.md). Training and checking are the same under every contract. `--contract contract-v1.1.json` runs the `miner.py` commands under the earlier contract, whose evaluation and pay are in [submission-contract.md](submission-contract.md) §5 and §6, and `--contract contract-v2.json` under the round contract of [rounds.md](rounds.md).

## 1. What you need

| Item | Need |
| --- | --- |
| Wallet | A Bittensor wallet whose hotkey is registered on the subnet, and the coldkey that owns it: the coldkey signs and pays for each submission (section 3) |
| Chain node | One that still holds the state of the day's blocks, for the check before paying (section 8). The network's public endpoint does, but may be slow or refuse requests when it is busy; a node of your own must be an archive node |
| Hugging Face | An account and a write token. Put it in `HF_TOKEN`. `--hf-token` also works, but the token then appears in the process list |
| Chain machine | Linux or macOS. The Bittensor SDK has no Windows build, so `submit` cannot run on Windows |
| Training GPU | NVIDIA, about 40 GB for LoRA in bf16, or 24 GB with QLoRA |
| Data | Your own invoices: page images, their OCR, and an invoice-v1 annotation for each, laid out as in section 5. The hidden benchmark stays with the validator |

`contract.json` is the contract. Read `base_model`, `base_revision`, `max_lora_rank`, `netuid`, `submission_fee` and `submissions_per_day` from that file. The values below are contract-v1.2 as shipped in this repo; when the owner publishes a new contract, follow the new file.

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

`miner.py` reads the wallet from `--wallet.name`, `--wallet.hotkey`, and `--wallet.path` (default `~/.bittensor/wallets`). Create the wallet and register the hotkey on the subnet with the Bittensor CLI that comes with `bittensor==11.3.0` before you commit.

Under contract-v1.2 a commitment is paid for: the wallet's coldkey, which must own the hotkey, signs it and pays the fee, `submission_fee` (0.15 TAO). `commit` and `submit` therefore need the coldkey on the machine they run on, and ask for its password if it is encrypted. Keep enough TAO in it for the fee.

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

`miner.py evaluate` runs the validator's engine and scorer, which need the private schema and `qc.py`, so it stops on a miner's machine with `pecunia-datasets not found`. Measure your adapter on invoices you held out of training, against [scoring-specification.md](scoring-specification.md). Under contract-v1.2 each document is scored on its own (score-v1.1, §15 there), from line items (0.30), header (0.20), VAT (0.15), math (0.15), JSON validity (0.05) and speed (0.05), over the categories that apply. A submission's score is the mean over the week's 20 documents: original US invoices, 2 of each difficulty tier from 1 to 10. To be paid, your best submission of the week must beat the base model by more than `margin` (0.015) on 20 more documents of the same kind (section 10).

## 8. Submit

```bash
source .venv-miner/bin/activate
export HF_TOKEN=hf_...          # a write token
python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --netuid N \
    --wallet.name miner --wallet.hotkey default
```

`submit` does five things, in this order:

1. Checks the package, and that `<repo>@<revision>:<hash>` is a valid commitment and fits in 128 bytes.
2. Checks on chain that the hotkey has a paid submission of the UTC day left: `submissions_per_day` (3). It counts the receipts of every block since 00:00 UTC, which takes up to a minute late in the day. If none is left, it stops before anything is uploaded or paid.
3. Uploads the package to a new **private** Hugging Face model repo and prints the revision (the upload's commit).
4. Pays for the commitment `<repo>@<revision>:<hash>` on channel `submission_channel` (1) of the subnet. The coldkey signs it and pays the channel's price, at most `submission_fee` (0.15 TAO): the chain refuses the commitment if the price is higher. The hash is bound to your hotkey, so nobody can replay the string from their own hotkey.
5. Makes the repo public.

It then prints the week the submission competes in, when that week closes, and when its results are due. Validators read it once it is `publish_grace_blocks` (25) blocks old.

The check in step 2 reads every block of the UTC day so far. The network's public endpoint limits the requests an address may make, so late in the day the check may take a while there. When the node refuses a request as one too many, `submit` waits and tries again, five times at most, waiting longer each time (10 seconds to 5 minutes); if the count still cannot be read, `submit` stops before paying. To use your own node, add `--chain-endpoint ws://<node>:9944`. For that check it must still hold the state of the day's blocks, as an archive node does. `--no-daily-check` skips that check and pays straight away; keeping count is then up to you, and a 4th submission of a day is refused by validators and not refunded. Under `--contract contract-v1.1.json`, `submit` commits without paying, and there is no daily check.

To run the steps one at a time: `upload`, then `commit --revision <revision>` (commit checks the day's count, pays and also publishes), then `publish` if you still need it. `commit --revision` first checks that the revision holds exactly the weights in the folder you name, and `publish` that your commitment on chain names the repo and the weights in it. Otherwise they stop without making anything public: a public repo whose weights your commitment does not name is an adapter anyone can commit as theirs.

**Use a new repo for every upload** (`you/pecunia-a1`, `you/pecunia-a2`, …). Publishing reveals the repo's whole history, so an adapter you uploaded and never committed would become public too. `submit` and `upload` refuse a repo that already exists.

If a step fails after the upload:

| What succeeded | What to run |
| --- | --- |
| Upload, then the commit failed (nothing was paid) | `python neurons/miner.py commit ./adapter --repo you/pecunia-a1 --revision <revision> --netuid N --wallet.name miner --wallet.hotkey default` |
| Commit, then making the repo public failed | `python neurons/miner.py publish --repo you/pecunia-a1 --netuid N --wallet.name miner --wallet.hotkey default` |

If you cannot tell whether the commitment went through (the connection dropped, say), run `status` (section 9) before you commit again: committing again pays again.

Make the repo public straight away. Validators try a repo that is private, gated or missing again for `max_retry_blocks` (600 blocks, about two hours) after the grace period; then the submission scores nothing, and what it paid is not refunded. The weights count as yours from the block you paid in, so a copy of them made meanwhile is refused. Uploading the same folder again needs a new repo name.

## 9. See your submission

```bash
python neurons/miner.py status --netuid N --wallet.name miner --wallet.hotkey default
```

This prints the hotkey's latest paid commitment and how many blocks ago it was made, the week under way and when it closes, and the paid submissions the hotkey made today (UTC) out of 3 (`--no-daily-check` skips that count). Each paid commitment replaces the last on chain, so earlier submissions of the week are not shown, though validators read them all from their receipts. `not a valid Pecunia commitment` means the chain text is not `<repo>@<40-hex>:<32-hex>`.

## 10. Rules worth knowing

These are contract-v1.2's. [weekly.md](weekly.md) has them in full.

- **Every paid commitment is a submission,** not only your latest: each competes in the week it was paid in.
- **Three a day.** At most `submissions_per_day` (3) paid submissions per hotkey per UTC day, by the time of the block they were paid in. The 4th and later are refused without being read.
- **Nothing is refunded.** What a submission paid stays paid, whatever becomes of it: over the daily limit, a copy, unreadable, broken, failed, or below the base model.
- **Your best submission counts.** Each is scored on the week's 20 documents. One that beats every submission your hotkey had scored that week is also scored on 20 more, the week's confirmation documents, whose scores nobody is shown before the week settles. Your entry is your best submission's confirmation score.
- **To earn,** your entry must beat the base model's confirmation score by more than `margin` (0.015). The hotkeys that do share the week's pay according to their entries. Their shares become the weights when the week settles (by Tuesday 12:00 UTC) and stay until the next week settles. If nobody beats the base model, the weights of the last week that paid stay.
- **The same package again changes nothing:** submitted again in the same week, it keeps its first scores, and pays again.
- **Copies earn nothing.** A copy of weights another hotkey committed earlier is refused before it runs. So is an altered copy (re-saved, rescaled, with noise added, or mixed with other packages), once it is downloaded, and a best submission that gives exactly the answers of another hotkey's earlier one. Building on your own earlier packages is fine.
- **Keep your repos public and intact** until the week has settled: a validator may need to read a submission again.
- **Keep the repo id short.** The commitment must fit 128 bytes, which leaves about 54 characters for the repo id. Each half is a Hugging Face name: it starts and ends with a letter or digit, and it contains no `--`, `..`, or `.git` ending.
- **Mind the time budgets.** A batch of documents may take 30 s (`max_seconds_per_document`) per document in it, and the week's 20 documents 1,800 s (`max_seconds_per_evaluation`) in all, as may the 20 confirmation documents. An adapter that rambles uses up its batch's time, and documents still running or not yet started when a budget runs out score nothing.

## Troubleshooting

| Message | Meaning |
| --- | --- |
| `the adapter does not meet contract-v1.2: …` | The package breaks a rule. The message lists up to 20 problems; a missing, extra or oversized file is reported on its own |
| `… the base model needs [r, in] and [out, r]` | A LoRA tensor's shape does not fit the base model: the adapter was trained for another model |
| `holds … at …, but the contract pins …` | `--model-dir` is a different commit from `base_revision`. Download the pinned revision with `hf download --revision` |
| `no module of … matches the contract's lora_module_pattern` | The folder is not the pinned Qwen3-VL checkpoint, so LoRA would attach to nothing |
| `the pattern matched N modules; the contract's model has 252` | Some language-model projections were not found. Training still starts; check that this is the right model |
| `is not empty. Use a new folder` | Pick a new `--out`. The script will not mix two packages |
| `page or OCR files of the pool are missing` | A manifest path does not exist on disk. Fix the pool before training |
| `documents have no OCR text` | Those examples are trained without the OCR text validators will provide. Run `scripts/preprocess_ocr.py` on the pool |
| `nothing was paid: this hotkey made 3 paid submissions today, the most a UTC day allows …` | Wait for the next UTC day: validators would refuse a 4th, and it would not be refunded |
| `nothing was paid: the chain node kept refusing requests from this address as too many …` | The public endpoint is busy, or limits this address. Try again later, use an archive node of your own, or `--no-daily-check` and keep count yourself |
| `nothing was paid: this hotkey's submissions today could not be read …` | The node no longer holds the day's blocks, or the connection failed. Use the network's public endpoint or an archive node of your own, or `--no-daily-check` and keep count yourself |
| `use a shorter Hugging Face repo name` | The commitment would be longer than 128 bytes |
| `not a valid commitment: …` | The repo id breaks Hugging Face's rules: for example `--`, `..`, or a `.git` ending |
| `… already exists. Use a new repo for each upload …` | Upload to a new repo |
| `ChainError: Account is not allowed to make commitments to the chain` | The hotkey is not registered on the subnet. The adapter is uploaded already: commit it with `commit --revision` once registered |
| `ChainError: Space Limit Exceeded for the current interval` | Too many commitments this epoch (each takes at least 100 of 3,100 bytes: 24 to 31 per hotkey). Commit the uploaded revision with `commit --revision` in the next epoch |
| `pecunia-datasets not found` | You ran `evaluate`, which needs the subnet owner's private scorer files. Miners cannot run it (section 7) |
