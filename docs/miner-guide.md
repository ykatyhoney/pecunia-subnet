# Miner guide

How to go from a checkout to a submitted adapter. The rules the validator enforces are in [weekly.md](weekly.md) and [submission-contract.md](submission-contract.md). Scoring is in [scoring-specification.md](scoring-specification.md).

You train a LoRA adapter on invoices you collect and annotate yourself, check that the package matches the contract, and submit it. Validators score it on invoices you never see. You cannot change the prompt, the decoder, or the scorer.

There is no public training pool. The subnet's own data and the hidden benchmark are private to the subnet owner and never published. You don't need them: everything in this guide runs without them, except `evaluate` (section 7). The output format you train for is the one in the prompt, [pecunia/prompt.py](../pecunia/prompt.py), and what is scored is in [scoring-specification.md](scoring-specification.md).

On testnet the subnet is netuid 661. `contract.json` names it (`network` `test`, `netuid` 661), so the commands below need neither `--network` nor `--netuid`. To use another subnet, pass both: either one alone must repeat the contract's.

This guide describes contract-v1.3 (`contract.json`): a competition every week, entered by paid submissions. It is closed until a contract sets its first week (`first_week`): until then `submit` and `commit` refuse to pay. How a week runs, how a submission is scored and what is paid are in [weekly.md](weekly.md). The package and its check are the same under both contracts. `--contract contract-v1.1.json` runs the `miner.py` commands under the earlier contract, whose evaluation and pay are in [submission-contract.md](submission-contract.md) §5 and §6.

## 1. What you need

| Item | Need |
| --- | --- |
| Wallet | A Bittensor wallet whose hotkey is registered on the subnet, and the coldkey that owns it: the coldkey signs and pays for each submission (section 3) |
| Chain node | One that still holds the state of the day's blocks, for the check before paying (section 8). The network's public endpoint does, but may be slow or refuse requests when it is busy; a node of your own must be an archive node |
| Hugging Face | An account and a write token. Put it in `HF_TOKEN`. `--hf-token` also works, but the token then appears in the process list |
| Chain machine | Linux or macOS. The Bittensor SDK has no Windows build, so `submit` cannot run on Windows |
| Training GPU | NVIDIA, about 40 GB for LoRA in bf16, or 24 GB with QLoRA |
| Data | Your own invoices: page images, their OCR, and an invoice-v1 annotation for each, laid out as in section 5. The hidden benchmark stays with the validator |

`contract.json` is the contract. Read `base_model`, `base_revision`, `max_lora_rank`, `netuid`, `first_week`, `submission_fee` and `submissions_per_day` from that file. The values below are contract-v1.3 as shipped in this repo; when the owner publishes a new contract, follow the new file.

## 2. Install

```bash
git clone <pecunia-subnet>
cd pecunia-subnet

python -m venv .venv-miner
source .venv-miner/bin/activate
pip install -e ".[miner]"             # chain and Hugging Face upload
```

Use `.venv-miner` for `check`, `submit`, and `status`. `check` has no GPU requirement. Train in an environment of your own (section 6).

## 3. Wallet

`miner.py` reads the wallet from `--wallet.name`, `--wallet.hotkey`, and `--wallet.path` (default `~/.bittensor/wallets`). Create the wallet and register the hotkey on the subnet with the Bittensor CLI that comes with `bittensor==11.3.0` before you commit.

Under contract-v1.3 a commitment is paid for: the wallet's coldkey, which must own the hotkey, signs it and pays the fee, `submission_fee` (0.15 TAO). `commit` and `submit` therefore need the coldkey on the machine they run on, and ask for its password if it is encrypted. Keep enough TAO in it for the fee.

The hotkey has to be registered for the commit, not for the upload. If `submit` uploads and then the chain rejects the commit because the hotkey is not registered, do not upload again. Register, then commit the revision you already uploaded (section 8).

## 4. Base model

Download the commit named by `base_revision`, with `--local-dir`, so the revision is recorded in the folder:

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
    --local-dir models/Qwen3-VL-8B-Instruct
```

`miner.py evaluate` refuses this folder when that recorded commit is different from the contract. A copy made some other way only produces a warning, and matching the pin is then up to you. Training on another checkpoint produces an adapter the validator will reject or score against the wrong model.

## 5. Pool layout

You build the pool yourself. Paths inside a manifest are relative to the pool root, which is two directories above the manifest (`pool/manifests/train.jsonl` → `pool/`).

```text
pool/
  manifests/train.jsonl
  pages/<document>_p1.png
  ocr/<document>_p1.json
  annotations/<document>.json
```

Each manifest line is one JSON object per document, with these fields:

| Field | Meaning |
| --- | --- |
| `document_id` | Unique id of the document |
| `parent_document_id` | The document this one was made from, or `null` |
| `page_paths` | Page images, in page order |
| `ocr_paths` | One OCR file per page, same order (below) |
| `annotation_path` | The document's invoice-v1 annotation, or `null` for a document without one |

`load_pool` keeps lines that have an `annotation_path` and ignores the rest, but it still uses unannotated lines to follow a document back to the one it was made from. Page images and OCR files must exist.

**Annotations** are one JSON object per document with exactly the fields of the prompt's skeleton (`SKELETON` in [pecunia/prompt.py](../pecunia/prompt.py)), following the rules in its `SYSTEM` text: only what the document prints, `null` for the rest, amounts as JSON numbers, rates as percentages, dates as `YYYY-MM-DD`, ISO currency and country codes. The annotation is the answer the model learns to give, so its mistakes become the adapter's.

**OCR** is one JSON file per page, `{"blocks": [{"text": "..."}]}`: the page's text blocks in reading order. `pecunia.prompt.page_text` reads each block's `text` and ignores any other key. Make the files with an OCR tool of your choice and list them in `ocr_paths`. Validators give the model OCR that the subnet owner made once for the hidden documents. A document with an empty `ocr_paths` reaches the model as `(no OCR text available)`, which is not what evaluation will show.

## 6. Train

Train with tools of your own. What validators show an adapter is fixed by the code, so build your examples the same way: the input with `pecunia.prompt.build` and `pecunia.prompt.load_image`, and the answer with `pecunia.prompt.ground_truth_json`. LoRA may sit only on the language-model projections that match the contract's `lora_module_pattern`, at a rank from 1 to `max_lora_rank` (64), in the package of [submission-contract.md](submission-contract.md) §1. Anything else changes the inputs validators show the adapter, or makes a package they refuse.

Then run `miner.py check` on the folder (section 7): it runs the checks validators run after download. Seed each run yourself, with a seed of your own: adapters trained from one seed start from the same weights, and validators compare weights to find copies (section 10).

## 7. Check and evaluate

```bash
source .venv-miner/bin/activate
python neurons/miner.py check ./adapter
```

`check` is what validators run after download. It prints rank, module count, size, and the sha256 of `adapter_model.safetensors`. It refuses extra files, a rank above the contract, tensors that are not language-model LoRA A/B weights, shapes that do not fit `module_shapes`, and weights that are NaN or infinite.

`miner.py evaluate` runs the validator's engine and scorer, which need the subnet owner's private files, so it stops on a miner's machine with `pecunia-datasets not found`. Measure your adapter on invoices of your own. Under contract-v1.3 each document is scored on its own (score-v1.1), and a submission's score is the mean over the week's exam documents. To be paid, your best submission of the week must beat the base model by more than `margin` (0.015) on the week's confirmation documents (section 10).

## 8. Submit

```bash
source .venv-miner/bin/activate
export HF_TOKEN=hf_...          # a write token
python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --wallet.name miner --wallet.hotkey default
```

`submit` does six things, in this order:

1. Checks the package, and that `<repo>@<revision>:<hash>` is a valid commitment and fits in 128 bytes.
2. Checks, by the chain's clock, that the competition is open: the contract sets a first week, and it has begun. Otherwise it stops before anything is uploaded or paid: validators ignore what is paid before the first week, and nothing is refunded.
3. Checks on chain that the hotkey has a paid submission of the UTC day left: `submissions_per_day` (3). It counts the receipts of every block since 00:00 UTC, which takes up to a minute late in the day. If none is left, it stops before anything is uploaded or paid.
4. Uploads the package to a new **private** Hugging Face model repo and prints the revision (the upload's commit).
5. Pays for the commitment `<repo>@<revision>:<hash>` on channel `submission_channel` (1) of the subnet. The coldkey signs it and pays the channel's price, at most `submission_fee` (0.15 TAO): the chain refuses the commitment if the price is higher. The hash is bound to your hotkey, so nobody can replay the string from their own hotkey.
6. Makes the repo public.

It then prints the week the submission competes in, when that week closes, and when its results are due. Validators read it once it is `publish_grace_blocks` (25) blocks old.

The check in step 3 reads every block of the UTC day so far. The network's public endpoint limits the requests an address may make, so late in the day the check may take a while there. When the node refuses a request as one too many, `submit` waits and tries again, five times at most, waiting longer each time (10 seconds to 5 minutes); if the count still cannot be read, `submit` stops before paying. To use your own node, add `--chain-endpoint ws://<node>:9944`. For that check it must still hold the state of the day's blocks, as an archive node does. `--no-daily-check` skips that check (never the one that the competition is open) and pays straight away; keeping count is then up to you, and a 4th submission of a day is refused by validators and not refunded. Under `--contract contract-v1.1.json`, `submit` commits without paying, and there is no daily check.

To run the steps one at a time: `upload`, then `commit --revision <revision>` (commit checks that the competition is open and the day's count, pays and also publishes), then `publish` if you still need it. `commit --revision` first checks that the revision holds exactly the weights in the folder you name, and `publish` that your commitment on chain names the repo and the weights in it. Otherwise they stop without making anything public: a public repo whose weights your commitment does not name is an adapter anyone can commit as theirs.

**Use a new repo for every upload** (`you/pecunia-a1`, `you/pecunia-a2`, …). Publishing reveals the repo's whole history, so an adapter you uploaded and never committed would become public too. `submit` and `upload` refuse a repo that already exists.

If a step fails after the upload:

| What succeeded | What to run |
| --- | --- |
| Upload, then the commit failed (nothing was paid) | `python neurons/miner.py commit ./adapter --repo you/pecunia-a1 --revision <revision> --wallet.name miner --wallet.hotkey default` |
| Commit, then making the repo public failed | `python neurons/miner.py publish --repo you/pecunia-a1 --wallet.name miner --wallet.hotkey default` |

If you cannot tell whether the commitment went through (the connection dropped, say), run `status` (section 9) before you commit again: committing again pays again.

Make the repo public straight away. Validators try a repo that is private, gated or missing again for `max_retry_blocks` (600 blocks, about two hours) after the grace period; then the submission scores nothing, and what it paid is not refunded. The weights count as yours from the block you paid in, so a copy of them made meanwhile is refused. Uploading the same folder again needs a new repo name.

## 9. See your submission

```bash
python neurons/miner.py status --wallet.name miner --wallet.hotkey default
```

This prints the hotkey's latest paid commitment and how many blocks ago it was made, whether the competition is closed or when it opens, the week under way and when it closes, and the paid submissions the hotkey made today (UTC) out of 3 (`--no-daily-check` skips that count). Each paid commitment replaces the last on chain, so earlier submissions of the week are not shown, though validators read them all from their receipts. `not a valid Pecunia commitment` means the chain text is not `<repo>@<40-hex>:<32-hex>`.

## 10. Rules worth knowing

These are contract-v1.3's. [weekly.md](weekly.md) has them in full.

- **Nothing counts before the first week.** The competition opens in the week the contract sets in `first_week`; while that is `null` it is closed. `submit` and `commit` refuse to pay until then, and validators ignore anything paid before it starts.
- **Every paid commitment is a submission,** not only your latest: each competes in the week it was paid in.
- **Three a day.** At most `submissions_per_day` (3) paid submissions per hotkey per UTC day, by the time of the block they were paid in. The 4th and later are refused without being read.
- **Nothing is refunded.** What a submission paid stays paid, whatever becomes of it: over the daily limit, a copy, unreadable, broken, failed, or below the base model.
- **Your best submission counts.** Each is scored on the week's exam. One that beats every submission your hotkey had scored that week is also scored on the week's confirmation documents, whose scores nobody is shown before the week settles. Your entry is your best submission's confirmation score.
- **To earn,** your entry must beat the base model's confirmation score by more than `margin` (0.015). The hotkeys that do share the week's pay in proportion to how far their entries beat it. Their shares become the weights when the week settles (by Tuesday 12:00 UTC) and stay until the next week settles. If nobody beats the base model, the weights of the last week that paid stay.
- **The same package again changes nothing:** submitted again in the same week, it keeps its first scores, and pays again.
- **Copies earn nothing.** A copy of weights another hotkey committed earlier is refused before it runs. So is an altered copy (re-saved, rescaled, with noise added, or mixed with other packages), once it is downloaded, and a best submission that answers as another hotkey's earlier one did. Building on your own earlier packages is fine.
- **Keep your repos public and intact** until the week has settled: a validator may need to read a submission again.
- **Keep the repo id short.** The commitment must fit 128 bytes, which leaves about 54 characters for the repo id. Each half is a Hugging Face name: it starts and ends with a letter or digit, and it contains no `--`, `..`, or `.git` ending.
- **Mind the time budgets.** A batch of documents may take 30 s (`max_seconds_per_document`) per document in it, and the week's exam 1,800 s (`max_seconds_per_evaluation`) in all, as may the confirmation documents. An adapter that rambles uses up its batch's time, and documents still running or not yet started when a budget runs out score nothing.

## Troubleshooting

| Message | Meaning |
| --- | --- |
| `the adapter does not meet contract-v1.3: …` | The package breaks a rule. The message lists up to 20 problems; a missing, extra or oversized file is reported on its own |
| `… the base model needs [r, in] and [out, r]` | A LoRA tensor's shape does not fit the base model: the adapter was trained for another model |
| `holds … at …, but the contract pins …` | `--model-dir` is a different commit from `base_revision`. Download the pinned revision with `hf download --revision` |
| `nothing was paid: the competition is closed, contract-v1.3 sets no first week …` | The competition has not opened: wait for the contract that sets its first week |
| `nothing was paid: the competition opens …, with week …` | The first week has not begun: submit from its start |
| `the contract cannot be used: … is contract-v…, and this release of the code runs …` | The contract file and the code are of different releases: use the contract file that came with the code |
| `--netuid … needs --network as well: …` (or `--network … needs --netuid as well`) | Name both to leave the contract's subnet, or neither to use it |
| `nothing was paid: this hotkey made 3 paid submissions today, the most a UTC day allows …` | Wait for the next UTC day: validators would refuse a 4th, and it would not be refunded |
| `nothing was paid: the chain node kept refusing requests from this address as too many …` | The public endpoint is busy, or limits this address. Try again later, use an archive node of your own, or `--no-daily-check` and keep count yourself |
| `nothing was paid: this hotkey's submissions today could not be read …` | The node no longer holds the day's blocks, or the connection failed. Use the network's public endpoint or an archive node of your own, or `--no-daily-check` and keep count yourself |
| `use a shorter Hugging Face repo name` | The commitment would be longer than 128 bytes |
| `not a valid commitment: …` | The repo id breaks Hugging Face's rules: for example `--`, `..`, or a `.git` ending |
| `… already exists. Use a new repo for each upload …` | Upload to a new repo |
| `ChainError: Account is not allowed to make commitments to the chain` | The hotkey is not registered on the subnet. The adapter is uploaded already: commit it with `commit --revision` once registered |
| `ChainError: Space Limit Exceeded for the current interval` | Too many commitments this epoch (each takes at least 100 of 3,100 bytes: 24 to 31 per hotkey). Commit the uploaded revision with `commit --revision` in the next epoch |
| `pecunia-datasets not found` | You ran `evaluate`, which needs the subnet owner's private scorer files. Miners cannot run it (section 7) |
