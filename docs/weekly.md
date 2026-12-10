# The weekly competition (contract-v1.2)

How the subnet runs under [contract.json](../contract.json) (`contract-v1.2`): a competition every week, entered by paid submissions. Each submission is a *pack*, scored on the week's 20 hidden invoices. Each hotkey's best pack of the week is checked on 20 more, and the week's pay is shared out by those scores.

The adapter package, the commitment text, the prompt and the decoding are those of [submission-contract.md](submission-contract.md) §1 to §4. How a document is scored is in [scoring-specification.md](scoring-specification.md), with the per-document score of §15 (score-v1.1). The earlier contract stays in the repo as [contract-v1.1.json](../contract-v1.1.json). The contract file a miner or validator is started with decides which one runs.

| | contract-v1.1 (`contract-v1.1.json`) | contract-v1.2 (`contract.json`) |
| --- | --- | --- |
| A submission | A commitment, free | A paid commitment on channel 1: 0.15 TAO from the coldkey |
| How many count | The latest commitment of each hotkey | Up to 3 per hotkey per UTC day, each a pack of its own |
| Scored on | A sample of the hidden benchmark, every day | The week's 20 documents, the same for every pack of the week |
| Paid for | Beating everything earlier by the margin | Each hotkey's best confirmed pack, shared by score |
| Weights change | After every evaluation | When a week settles, for the whole next week |

## 1. The week

- A week runs from Tuesday 00:00 UTC to the next Tuesday 00:00 UTC, by the chain's block timestamps. Week *w* is ⌊(t − `round_offset_seconds`) / `round_seconds`⌋, with t in unix seconds, `round_seconds` 604,800 and `round_offset_seconds` 432,000.
- A pack competes in the week of the block it was paid in.
- A week's results are due by its *settle time*, `settle_seconds` (43,200, 12 hours) after it closes: Tuesday 12:00 UTC.
- For example, week 2971 runs from Tuesday 15 December 2026 00:00 UTC to Tuesday 22 December 00:00 UTC, and settles by 12:00 UTC that day.

```text
Tue 00:00                                  Tue 00:00              Tue 12:00
────┬────────────────────────────────────────┬──────────────────────┬────────────────────►
    week w: packs are scored as they come,   week w closes; packs   week w's results are due; its
    in the order they were paid              still queued finish    weights hold until week w+1 settles
```

## 2. Submitting

`python neurons/miner.py submit ./adapter --repo you/pecunia-a1 ...` ([miner guide](miner-guide.md) §8) does five things, in this order:

1. Checks the package.
2. Reads the chain to check that the hotkey has a paid submission of the UTC day left.
3. Uploads the package to a new private Hugging Face repo.
4. Pays for a commitment of `<repo>@<revision>:<hash>` ([submission-contract.md](submission-contract.md) §2) on channel `submission_channel` (1) of the subnet. The coldkey that owns the hotkey signs it and pays the channel's price, which `submit` caps at `submission_fee` (150,000,000 rao: 0.15 TAO).
5. Makes the repo public.

**Rules:**
- **Three a day.** A hotkey may make `submissions_per_day` (3) paid submissions per UTC day, by the timestamp of the block they were paid in, counted in the order they were paid. The 4th and later of a day are refused (`over_daily_limit`) without being read. Each hotkey has its own 3, also when several hotkeys share a coldkey.
- **Nothing is refunded.** The fee pays for a submission, whatever becomes of it. A pack refused over the daily limit or as a copy keeps what it paid, and so does one whose repo cannot be read, that breaks the contract, that fails to run, or that scores below the base model.
- **Receipts are the submissions.** Validators find packs in the chain's receipts of paid commitments (`Commitments.CommitmentBurned` events on the subnet's channel), not in the commitment each hotkey holds now, so every pack of the week counts, not only a hotkey's latest.
  - A receipt for less than the fee is not a submission.
  - A pack's commitment is the text its receipt paid for: written in that block, with the receipt's content hash. If a hotkey pays twice in one block, the second text replaces the first before the block ends, and the first pack scores nothing, though it counts as one of the day's 3.
  - A paid text that is not a valid commitment ([submission-contract.md](submission-contract.md) §2) scores nothing, and counts as one of the day's 3.
- **Make the repo public straight away.** Validators read a pack `publish_grace_blocks` (25) blocks after its receipt. A repo that is still private, gated or missing then is tried again for `max_retry_blocks` (600 blocks, about two hours), and then the pack scores nothing. While Hugging Face itself is down, that time does not run.
- **Keep the repo public and intact** until the week has settled: a validator may need to read it again.
- **Use a new repo for every upload,** and keep the repo id short ([submission-contract.md](submission-contract.md) §2).

`submit` counts the day's paid submissions from the receipts of every block since 00:00 UTC, so it needs a node that still holds those blocks' state. The network's public endpoint holds it, but it limits the requests an address may make, and may be slow or refuse requests when it is busy. When the node refuses a request as one too many, `submit` waits and tries again, five times at most, waiting longer each time (10 seconds to 5 minutes); if the count still cannot be read, nothing is paid and the message says why. A node of your own, given with `--chain-endpoint`, has no such limit but must be an archive node. `--no-daily-check` pays without counting; keeping count is then up to you.

## 3. The week's documents

Each week, every validator draws from its hidden pool:
- **the exam:** `documents_per_tier` (2) documents of each tier in `exam_tiers` (1 to 10), 20 in all;
- **the confirmation set:** 20 more, drawn the same way, none of them in the exam.

Only original documents of `exam_country` (US) are drawn: no scan or photo made from another document. The draw is seeded with the contract version, the netuid, the week, and the hash of the last block at or before the week's start. So validators with the same pool draw the same documents, and nobody can know them before the week starts. Every pack of the week runs on the same exam.

## 4. Scoring a pack

1. **Order.** Packs are scored one at a time, in the order they were paid: by block, then by place in the block.
2. **The base model first.** Before the week's first pack, the base model runs on the exam and on the confirmation set.
3. **The exam.** A pack's score is the mean of its 20 document scores (score-v1.1). Once a pack is scored, the validator's status shows each of its documents' tier and score, and the base model's: never the documents themselves.
4. **The confirmation.** A pack that scores higher than every pack its hotkey had scored before it that week also runs on the confirmation set, at once, from the same download. Its confirmation score is not shown. A pack that does not beat its hotkey's best so far is not confirmed: it cannot be that hotkey's best.
5. **Once per package.** A package (weights and config) that the same hotkey submits again in the same week is not run again: it keeps its first scores.
6. **Budgets** are those of [submission-contract.md](submission-contract.md) §4: `max_seconds_per_document` (30) seconds per document of a batch, and `max_seconds_per_evaluation` (1,800) for the exam's 20 documents, and again for the confirmation set's.
7. **Failures.** A package that breaks the contract, does not match its commitment, or that the engine cannot load scores nothing. An evaluation that fails without showing the adapter at fault (the validator ran out of memory, say) is tried again in later passes, three times in all, before the pack scores nothing. Problems on the validator's own machine never count against a pack: they are retried until they clear.

## 5. Copies

- **The same weights.** The first hotkey to commit a set of weights owns them, by the block of its commitment (at the same block, the hotkey whose ss58 address sorts first). A pack of another hotkey with those weights is refused (`copy`) before it runs, and scores nothing.
- **Altered copies.** A package that copies packages other hotkeys committed earlier (re-saved, rescaled, re-factored, padded, with noise added, or mixed from several) is refused once it is downloaded, before it runs ([submission-contract.md](submission-contract.md) §6, rule 3).
- **The same answers.** When the week settles, a hotkey's best pack is refused as a copy if it gave exactly the same answer as an earlier pack of another hotkey on every document both ran where either of them is wrong, and there are at least 5 such documents. A document where either gave no answer, or where both gave the base model's answer, is left out. Packs trained apart differ somewhere among their mistakes.
- **Your own work is yours.** A hotkey's packages are never compared with its own: building on your own packs is fine. A hotkey that submits its own weights again keeps the place of its first commitment of them, so a copy made in between cannot come first.

## 6. The settle and the weights

1. **When.** A week settles once the receipts of all its blocks are read and every pack it queued has been scored: normally soon after it closes, before its settle time. A queue longer than a validator can run holds a week back for 12 hours past its settle time at most. Packs not run by then score nothing (and are not refunded), and the week settles without them.
2. **Each hotkey's entry** is the confirmation score of its best pack: the first of its packs to reach its best exam score. If that pack was found, after it was scored, to copy another hotkey's package (the first two rules of §5), the best of the hotkey's other confirmed packs counts instead. If it gave the same answers as an earlier pack of another hotkey (the third rule), the hotkey has no entry that week.
3. **The bar.** An entry is paid only if it beats the base model's confirmation score by more than `margin` (0.015).
4. **The shares.** With `pay` set to `"score"`, a paid hotkey's share is its entry divided by the sum of the paid entries. (`"gain"` shares by how far each entry beats the base model's score instead.)
5. **The weights** are the shares, from the settle until the next week settles. The validator sets them whenever the chain's rate limit allows, on the hotkeys still registered: the share of a hotkey that has left is spread over the others. No weight is ever set on the subnet owner's uids.
6. **A week nobody wins** (no entry clears the bar) keeps the weights of the last week that paid.

## 7. Running a validator

```bash
python neurons/validator.py --netuid N --wallet.name validator --wallet.hotkey default \
    --benchmark /data/hidden/manifests/*.jsonl --model-dir /models/Qwen3-VL-8B-Instruct \
    --chain-endpoint ws://<archive node>:9944
```

- **An archive node of your own is needed.** Packs are read from the events of past blocks: on a first start from the start of the week under way, and after a stop from where the validator stopped. A pruned node, which keeps the state of its last few hundred blocks only, cannot serve them. The network's public endpoint holds them, but it limits the requests an address may make, far below the call per block a validator needs, so it is no substitute. At start-up the validator reads a block a week old and stops if its node cannot serve it.
- **Catching up.** Reading receipts takes a call to the node for every block (50,400 a week), so a first start late in a week takes minutes, and logs its progress. Receipts are read up to the newest finalized block.
- **`--check-endpoint`.** With a second node, both must agree on every receipt and on the block hash that seeds the week's draw.
- **The pool** must hold, for each tier in `exam_tiers`, at least twice `documents_per_tier` original documents of `exam_country`, with their page images and OCR. The validator checks this at start-up.
- **State.** The default `--state-dir` is `~/.pecunia/validator/<network>-<netuid>-weeks`. A validator refuses a state written under another contract, so contract-v1.1 (`--contract contract-v1.1.json`) and contract-v1.2 never share one. `state.json` keeps the last three weeks (the one open, the one settling, and the last settled): their documents by id, the base model's scores, and each pack's score and answer digest for every document, the confirmation set's included. Keep it as private as the pool.
- **Status heartbeat** ([validator guide](validator-guide.md) §7). It also carries the last week settled and each hotkey's paid submissions of the UTC day. A pack's job and result name the pack by its receipt's block and place in the block, and its exam result carries its 20 tiers and scores and the base model's. Every pack ends with a result: its exam result, a refusal as a copy or over the daily limit, or `failed` when it scores nothing for any other reason. A confirmation's result is never sent.

## 8. Troubleshooting

| Message | Meaning |
| --- | --- |
| `nothing was paid: this hotkey made 3 paid submissions today, the most a UTC day allows` | Wait for the next UTC day: a 4th would be refused and not refunded |
| `nothing was paid: the chain node kept refusing requests from this address as too many …` | The public endpoint is busy, or limits this address: try again later, use an archive node of your own, or `--no-daily-check` and keep count yourself |
| `nothing was paid: this hotkey's submissions today could not be read …` | The node does not hold the state of the day's blocks, or the connection failed: use the network's public endpoint or an archive node of your own, or `--no-daily-check` and keep count yourself |
| `contract-v1.2 reads paid submissions from the events of past blocks, and the chain node cannot serve block …` | The validator's node is pruned: use an archive node of your own |
| `… paid for submission 4 of a day that allows 3: refused, and not refunded` | A pack over the daily limit |
| `… paid for a commitment that names no package: it scores nothing` | The paid text is not a valid commitment, or a second payment of that hotkey in the same block replaced it |
| `a commitment of … paid … rao, less than the fee: not a submission` | A commitment on the channel that did not pay the fee |
| `week …: N packs were not run before it had to settle; they score nothing` | The queue was longer than the validator could run by 12 hours past the settle time |
| `the pool has too few original US documents for a week: …` | Add original documents of the tiers named |
| `the two chain nodes disagree about …` | The nodes disagree about a receipt or a block hash: check both |
