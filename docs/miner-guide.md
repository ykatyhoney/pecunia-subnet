# Miner guide

How to go from a checkout to a submitted adapter. The rules the validator enforces are in [weekly.md](weekly.md) and [submission-contract.md](submission-contract.md). What is scored is in [scoring-specification.md](scoring-specification.md).

You train a LoRA adapter, check that the package matches the contract, and submit it. Validators score it on documents you never see. You cannot change the prompt, the decoder, or the scorer. The hidden benchmark is private and never published.

On testnet the subnet is netuid 661. `contract.json` names it (`network` `test`, `netuid` 661), so the commands below need neither `--network` nor `--netuid`. To use another subnet, pass both: either one alone must repeat the contract's.

This guide describes contract-v1.3 (`contract.json`): a competition every week, entered by paid submissions. It is closed until a contract sets its first week (`first_week`): until then `submit` and `commit` refuse to pay. How a week runs and what is paid are in [weekly.md](weekly.md).

## 1. What you need

| Item | Need |
| --- | --- |
| Wallet | A Bittensor wallet whose hotkey is registered on the subnet, and the coldkey that owns it: the coldkey signs and pays for each submission (section 3) |
| Chain node | One that still holds the state of the day's blocks, for the check before paying (section 7). The network's public endpoint does, but may be slow or refuse requests when it is busy; a node of your own must be an archive node |
| Hugging Face | An account and a write token. Put it in `HF_TOKEN`. `--hf-token` also works, but the token then appears in the process list |
| Machine | Linux or macOS. The Bittensor SDK has no Windows build, so `submit` cannot run on Windows |

`contract.json` is the contract. Read `base_model`, `base_revision`, `max_lora_rank`, `netuid`, `first_week`, `submission_fee` and `submissions_per_day` from that file. When the owner publishes a new contract, follow the new file.

## 2. Install

```bash
git clone <pecunia-subnet>
cd pecunia-subnet

python -m venv .venv-miner
source .venv-miner/bin/activate
pip install -e ".[miner]"             # chain and Hugging Face upload
```

Use `.venv-miner` for `check`, `submit`, and `status`. `check` has no GPU requirement.

Settings go in a `.env` file: `cp .env.example .env`, fill it in, then `set -a; . ./.env; set +a` before you run the miner (the code does not read `.env` itself). Never commit `.env`; `.gitignore` already skips it.

## 3. Wallet

`miner.py` reads the wallet from `--wallet.name`, `--wallet.hotkey`, and `--wallet.path` (default `~/.bittensor/wallets`). Create the wallet and register the hotkey on the subnet with the Bittensor CLI that comes with `bittensor==11.3.0` before you commit.

A commitment is paid for: the wallet's coldkey, which must own the hotkey, signs it and pays the fee, `submission_fee` in `contract.json`. `commit` and `submit` therefore need the coldkey on the machine they run on, and ask for its password if it is encrypted. Keep enough TAO in it for the fee.

The hotkey has to be registered for the commit, not for the upload. If `submit` uploads and then the chain rejects the commit because the hotkey is not registered, do not upload again. Register, then commit the revision you already uploaded (section 7).

## 4. Base model

Download the commit named by `base_revision`, with `--local-dir`, so the revision is recorded in the folder:

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
    --local-dir models/Qwen3-VL-8B-Instruct
```

Train on this commit. An adapter trained on another checkpoint is rejected or scored against the wrong model.

## 5. The package

What validators show an adapter is fixed by the code: the input is built with `pecunia.prompt.build` and `pecunia.prompt.load_image`, the answer format is `pecunia.prompt.ground_truth_json`, and the OCR text the model receives is one JSON file per page, `{"blocks": [{"text": "..."}]}`, in reading order ([pecunia/prompt.py](../pecunia/prompt.py)). Build your own examples the same way.

LoRA may sit only on the language-model projections that match the contract's `lora_module_pattern`, at a rank from 1 to `max_lora_rank` (64), in the package of [submission-contract.md](submission-contract.md) §1. Anything else is a package validators refuse.

Run your own seed: validators compare weights to find copies (section 9).

## 6. Check

```bash
source .venv-miner/bin/activate
python neurons/miner.py check ./adapter
```

`check` is what validators run after download. It prints rank, module count, size, and the sha256 of `adapter_model.safetensors`. It refuses extra files, a rank above the contract, tensors that are not language-model LoRA A/B weights, shapes that do not fit `module_shapes`, and weights that are NaN or infinite.

`miner.py evaluate` runs the validator's engine and scorer. It needs the subnet owner's private files, so it stops on a miner's machine.

## 7. Submit

```bash
source .venv-miner/bin/activate
export HF_TOKEN=hf_...          # a write token
python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --wallet.name miner --wallet.hotkey default
```

`submit` does six things, in this order:

1. Checks the package, and that `<repo>@<revision>:<hash>` is a valid commitment and fits in 128 bytes.
2. Checks, by the chain's clock, that the competition is open: the contract sets a first week, and it has begun. Otherwise it stops before anything is uploaded or paid: validators ignore what is paid before the first week, and nothing is refunded.
3. Checks on chain that the hotkey has a paid submission of the UTC day left: `submissions_per_day`. It counts the receipts of every block since 00:00 UTC, which takes up to a minute late in the day. If none is left, it stops before anything is uploaded or paid.
4. Uploads the package to a new **private** Hugging Face model repo and prints the revision (the upload's commit).
5. Pays for the commitment `<repo>@<revision>:<hash>` on channel `submission_channel` of the subnet. The coldkey signs it and pays the channel's price, at most `submission_fee`: the chain refuses the commitment if the price is higher. The hash is bound to your hotkey, so nobody can replay the string from their own hotkey.
6. Makes the repo public.

It then prints the week the submission competes in, when that week closes, and when its results are due. Validators read it once it is `publish_grace_blocks` blocks old.

The check in step 3 reads every block of the UTC day so far. The network's public endpoint limits the requests an address may make, so late in the day the check may take a while there. When the node refuses a request as one too many, `submit` waits and tries again, five times at most; if the count still cannot be read, `submit` stops before paying. To use your own node, add `--chain-endpoint ws://<node>:9944`; for that check it must still hold the state of the day's blocks, as an archive node does. `--no-daily-check` skips that check (never the one that the competition is open) and pays straight away; keeping count is then up to you, and a submission over the daily limit is refused by validators and not refunded.

To run the steps one at a time: `upload`, then `commit --revision <revision>` (commit checks that the competition is open and the day's count, pays and also publishes), then `publish` if you still need it. `commit --revision` first checks that the revision holds exactly the weights in the folder you name, and `publish` that your commitment on chain names the repo and the weights in it. Otherwise they stop without making anything public.

**Use a new repo for every upload** (`you/pecunia-a1`, `you/pecunia-a2`, …). Publishing reveals the repo's whole history. `submit` and `upload` refuse a repo that already exists.

If a step fails after the upload:

| What succeeded | What to run |
| --- | --- |
| Upload, then the commit failed (nothing was paid) | `python neurons/miner.py commit ./adapter --repo you/pecunia-a1 --revision <revision> --wallet.name miner --wallet.hotkey default` |
| Commit, then making the repo public failed | `python neurons/miner.py publish --repo you/pecunia-a1 --wallet.name miner --wallet.hotkey default` |

If you cannot tell whether the commitment went through (the connection dropped, say), run `status` (section 8) before you commit again: committing again pays again.

Make the repo public straight away. Validators retry a repo that is private, gated or missing for `max_retry_blocks` after the grace period; then the submission scores nothing, and what it paid is not refunded.

## 8. See your submission

```bash
python neurons/miner.py status --wallet.name miner --wallet.hotkey default
```

This prints the hotkey's latest paid commitment and how many blocks ago it was made, whether the competition is closed or when it opens, the week under way and when it closes, and the paid submissions the hotkey made today (UTC) out of `submissions_per_day` (`--no-daily-check` skips that count). Each paid commitment replaces the last on chain, so earlier submissions of the week are not shown, though validators read them all from their receipts. `not a valid Pecunia commitment` means the chain text is not `<repo>@<40-hex>:<32-hex>`.

## 9. Rules worth knowing

These are contract-v1.3's. [weekly.md](weekly.md) has them in full.

- **Emission split.** On mainnet, 80% of the miner emission will go to approved data providers and 20% to model miners. If only one of the two groups has anyone to pay, that group will get all of it. The owner's validator will set the weights. The rest of these rules decide how the model miners' 20% is shared.
- **Nothing counts before the first week.** The competition opens in the week the contract sets in `first_week`; while that is `null` it is closed.
- **Every paid commitment is a submission,** not only your latest: each competes in the week it was paid in.
- **A daily limit.** At most `submissions_per_day` paid submissions per hotkey per UTC day, by the time of the block they were paid in. Later ones are refused without being read.
- **Nothing is refunded.** What a submission paid stays paid, whatever becomes of it: over the daily limit, a copy, unreadable, broken, failed, or below the base model.
- **Your best submission counts.** Each is scored on the week's exam. One that beats every submission your hotkey had scored that week is also scored on the week's confirmation documents, whose scores nobody is shown before the week settles. Your entry is your best submission's confirmation score.
- **To earn,** your entry must beat the base model's confirmation score by more than `margin`. The hotkeys that do share the model pay by how far their entries beat it (`pay`: gain). Their shares become the model miners' weights when the week settles and stay until the next week settles. If no entry beats the base model by more than `margin`, the shares of the last week that paid stay.
- **The same package again changes nothing:** submitted again in the same week, it keeps its first scores, and pays again.
- **Copies earn nothing.** A copy of weights another hotkey committed earlier is refused before it runs. So is an altered copy, once it is downloaded. Building on your own earlier packages is fine.
- **Keep your repos public and intact** until the week has settled: a validator may need to read a submission again.
- **Keep the repo id short.** The commitment must fit 128 bytes, which leaves about 54 characters for the repo id. Each half is a Hugging Face name: it starts and ends with a letter or digit, and it contains no `--`, `..`, or `.git` ending.
- **Mind the time budgets.** `max_seconds_per_document` per document and `max_seconds_per_evaluation` for a whole evaluation. Documents still running or not yet started when a budget runs out score nothing.

## Troubleshooting

| Message | Meaning |
| --- | --- |
| `the adapter does not meet contract-v1.3: …` | The package breaks a rule. The message lists up to 20 problems; a missing, extra or oversized file is reported on its own |
| `… the base model needs [r, in] and [out, r]` | A LoRA tensor's shape does not fit the base model: the adapter was trained for another model |
| `nothing was paid: the competition is closed, contract-v1.3 sets no first week …` | The competition has not opened: wait for the contract that sets its first week |
| `nothing was paid: the competition opens …, with week …` | The first week has not begun: submit from its start |
| `the contract cannot be used: … is contract-v…, and this release of the code runs …` | The contract file and the code are of different releases: use the contract file that came with the code |
| `--netuid … needs --network as well: …` (or `--network … needs --netuid as well`) | Name both to leave the contract's subnet, or neither to use it |
| `nothing was paid: this hotkey made … paid submissions today, the most a UTC day allows …` | Wait for the next UTC day: validators would refuse another, and it would not be refunded |
| `nothing was paid: the chain node kept refusing requests from this address as too many …` | The public endpoint is busy, or limits this address. Try again later, use an archive node of your own, or `--no-daily-check` and keep count yourself |
| `nothing was paid: this hotkey's submissions today could not be read …` | The node no longer holds the day's blocks, or the connection failed. Use the network's public endpoint or an archive node of your own, or `--no-daily-check` and keep count yourself |
| `use a shorter Hugging Face repo name` | The commitment would be longer than 128 bytes |
| `not a valid commitment: …` | The repo id breaks Hugging Face's rules: for example `--`, `..`, or a `.git` ending |
| `… already exists. Use a new repo for each upload …` | Upload to a new repo |
| `ChainError: Account is not allowed to make commitments to the chain` | The hotkey is not registered on the subnet. The adapter is uploaded already: commit it with `commit --revision` once registered |
| `ChainError: Space Limit Exceeded for the current interval` | Too many commitments this epoch. Commit the uploaded revision with `commit --revision` in the next epoch |
