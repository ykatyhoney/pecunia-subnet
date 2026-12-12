# Submission Contract (contract-v1.1 and contract-v1.3)

What a miner submits, and how validators fetch, run and rank it. The values live in [contract.json](../contract.json) (contract-v1.3), which the subnet owner publishes, and in [contract-v1.1.json](../contract-v1.1.json) for the earlier contract; the code that enforces them is in [pecunia/](../pecunia/). Scoring itself is defined in [scoring-specification.md](scoring-specification.md).

Sections 1 to 4 hold under both contracts. Sections 5 and 6 are contract-v1.1's. Under contract-v1.3 a submission is a paid commitment, from the contract's first week on, and how it is evaluated and paid is in [weekly.md](weekly.md).

## 1. What a miner submits

A LoRA adapter for the round's base model, as written by PEFT's `save_pretrained`:

| File | Required | Rules |
| --- | --- | --- |
| `adapter_config.json` | Yes | At most 64 KiB. `peft_type` `LORA`; `r` from 1 to `max_lora_rank` (64); a `lora_alpha` above 0 and at most 1,000,000; `target_modules` set; `bias` `none`; `init_lora_weights` true, false or one vLLM can serve (`gaussian`, `eva`, `orthogonal`, `mica`, `lora_ga`); none of `use_dora`, `use_qalora`, `use_bdlora`, `modules_to_save`, `rank_pattern`, `alpha_pattern`, `layers_to_transform`, `layer_replication`, `lora_bias`, `alora_invocation_tokens` or `trainable_token_indices` |
| `adapter_model.safetensors` | Yes | LoRA A/B weights only: 2-D tensors in F16, BF16 or F32 that fill the file exactly, with no NaN or infinite value; at most `max_adapter_bytes` (1 GiB) |
| `metadata.json`, `README.md` | No | Free-form; never downloaded by validators |

- **Only the language model is adapted.** Every adapted module must match `lora_module_pattern`: the attention and MLP projections of `model.language_model.layers.*`, for the base model's `num_layers` (36) layers. The vision encoder and its merger stay frozen, so all adapters run in the same inference engine.
- **Shapes fit the base model.** For a layer with `in` inputs and `out` outputs (`module_shapes`: q/o 4096→4096, k/v 4096→1024, gate/up 4096→12288, down 12288→4096), `lora_A` is `[r, in]` and `lora_B` is `[out, r]`.
- **One rank per adapter.** Every A/B pair has rank `r`.
- **The config is part of the submission.** `lora_alpha` scales the weights, so the same weights with another `adapter_config.json` are another submission (section 6).
- **Nothing executes.** Validators download only `adapter_config.json` and `adapter_model.safetensors` and read them as data (JSON and the safetensors header); anything else in the repo is ignored. `miner.py check` also refuses other files in the folder, apart from `metadata.json`, `README.md` and `.gitattributes`, so nothing unexpected is uploaded.

Check a package before submitting with `python neurons/miner.py check ./adapter`.

## 2. Publishing and committing

1. **Upload to a new, private Hugging Face model repo.** The upload creates a commit; its 40-hex id is the *revision*.
2. **Commit on chain:** `<repo>@<revision>:<sha>`, under contract-v1.3 as a paid commitment on channel `submission_channel` (1), signed by the coldkey that owns the hotkey, which pays `submission_fee` (0.15 TAO) ([weekly.md](weekly.md) §2). `<revision>` is in lowercase hex. `<sha>` is the first 32 characters of the lowercase hex sha256 of the UTF-8 text *weights hash* + *hotkey*, where *weights hash* is the lowercase hex sha256 of `adapter_model.safetensors` and *hotkey* is your hotkey's ss58 address. The commitment must fit 128 bytes, which leaves about 54 characters for the repo id.
3. **Make the repo public.** Validators wait `publish_grace_blocks` (25) blocks after a commitment before reading it. Under contract-v1.1 they read commitments at the start of every pass and again after every evaluation. A repo that is still private, gated or missing then is tried again at the start of every pass, and once it can be read, the submission ranks from the block it was read, not from its commitment (its weights still count as yours from the commitment, rule 3 of section 6). Under contract-v1.3 it is tried again for `max_retry_blocks`, and then scores nothing ([weekly.md](weekly.md) §2).

`python neurons/miner.py submit ./adapter --repo you/name` does all three in that order. Keeping the repo private until the commitment is on chain means nobody can copy the weights and commit them first. Binding the hash to the hotkey means nobody can replay your commitment string: it fails verification for any other hotkey.

**Rules:**
- **A new repo for each upload.** Publishing makes a repo's whole history public, including any revision uploaded but never committed, so `miner.py` refuses to upload to a repo that already exists.
- **A valid repo id:** `<namespace>/<name>`, with letters, digits, `.`, `_` and `-`; each part starts and ends with a letter or digit; no `--` or `..`; no `.git` ending. Validators ignore commitments that break this or are longer than 128 bytes.
- **One active submission per hotkey under contract-v1.1:** its latest commitment. A commitment made before the hotkey's current registration is ignored, so a hotkey registered again must commit again. Under contract-v1.3 every paid commitment is a submission, up to `submissions_per_day` (3) per hotkey per UTC day.
- **The revision pins the files exactly.** Validators read the revision's file list (sizes and hashes) and `adapter_config.json` first, and refuse oversized files and weights that do not match `<sha>`. Weights stored in LFS (the default for `.safetensors` on Hugging Face) are checked from their listed hash, before any download; weights stored in git itself are downloaded to be hashed. Every downloaded file is checked against the Hub's hashes.
- **Keep the repo public and its history intact,** while the commitment is active and afterwards: a replaced record may still be scored (section 6), and under contract-v1.3 a pack may be read again until its week has settled.

## 3. Model input (prompt-v1)

Validators build every document's input with `pecunia.prompt.build`. Miners must build their training examples with the same function, so an adapter sees at evaluation exactly what it was trained on.

| Part | Content |
| --- | --- |
| System message | The instruction and a JSON skeleton of every invoice-v1 field (`pecunia/prompt.py`, `SYSTEM`) |
| Images | Up to `max_pages` (8) page images, in page order. Each is turned upright from its EXIF orientation, has any transparency flattened onto white, is converted to RGB and is scaled down (never up) to at most `max_image_pixels` (1,048,576) with both sides multiples of 32 (`load_image`) |
| Text | The OCR text of every page, made once by the pool owner, under `## Page n` headings, then the request for the invoice-v1 JSON |

## 4. Model output and decoding

- **Output:** exactly one invoice-v1 JSON object and nothing else. Wrapping it in a code fence costs format points ([scoring-specification.md](scoring-specification.md)).
- **Decoding:** greedy (temperature 0), at most `max_new_tokens` (8,192) new tokens, context `max_model_len` (32,768), fixed seed.
- **Time budget:** documents run in batches of up to 32, and every batch, a shorter last one too, may take `max_seconds_per_document` (30) seconds for each of 32 documents; documents still running when that budget is spent are stopped and score nothing. All of one adapter's documents share `max_seconds_per_evaluation` (1,800 seconds); documents not started by then score nothing too. Each finished document is charged its share of its batch's time, by tokens generated, for the speed score.
- **Rejected documents:** if the engine rejects a batch (a prompt that is too long, say), its documents run again one at a time, within the batch's own time budget, and only the rejected one scores nothing.
- **Engine:** vLLM 0.33.0 in bf16, with the base model at `base_revision` loaded from a local copy and one miner's adapter loaded at a time. LoRA is applied only to the language model's q/k/v/o and gate/up/down projections. Adapters are tensors only, so nothing a miner submits executes.
- **Same for everyone:** every adapter in a round, or in a week, runs on the same documents, in the same batches, with the engine's caches cleared before each one.

## 5. Evaluation

This section is contract-v1.1's. Under contract-v1.3 see [weekly.md](weekly.md) §3 and §4.

| Step | Rule |
| --- | --- |
| Round | `round_blocks` (7,200, about a day) blocks. The round's documents are a sample of the hidden benchmark, drawn with the seed `<contract version>:<netuid>:<round index>`: whole lineages (an invoice's PDF, scans and photos, and scans of those) are added until there are at least `documents_per_round` (200), so a round can hold a few more. If the documents' page or OCR files change mid-round, the round starts over at the next pass; changes to manifests, annotations, the contract, the netuid or the scorer's files take effect, and start the round over, when the validator restarts |
| Base model | Scored once per round, without an adapter |
| Reading a commitment | After the grace period, the validator reads the revision's file list and `adapter_config.json`. That names the *package*, the weights and config together, without downloading the weights |
| Order | Submissions are evaluated in ranking order (section 6), at most `max_evaluations_per_hotkey` (3) per hotkey and round. Once read, a hotkey's later commitment replaces its earlier one and waits for the next round; until then the hotkey earns only through its ghosts (section 6, rule 5). Each package is evaluated once per round, whoever committed it: a copy costs no evaluation, and a submission over its hotkey's cap is still ranked if another hotkey's copy of the same package gets it scored |
| Failures | A submission whose files break section 1 or do not match the commitment, whose repo turns private or gone after it was first read, or that fails to run, scores nothing for the round. Failures that may pass (timeouts, lost connections, HTTP 429 and 5xx) are retried; one scores nothing for the round once it has lasted `max_retry_blocks` (600, about two hours), counted from the last outage, and requests of that kind (reading commitments, or downloading packages) have worked for other submissions since. A pass in which every request of a kind failed counts as an outage unless a request that worked before for another commitment still works when the validator repeats it; then the failures are the submissions' own. So an outage of either fails no one, and a submission that can never be fetched holds the ranking back for `max_retry_blocks` at most. An evaluation that fails without showing the adapter at fault (the validator ran out of memory, say) is tried again in the next passes, three times in all, before the package scores nothing for the round. Problems on the validator's own machine, such as a full disk or an unreadable page or OCR file, never count against a miner: they are retried until they clear. A commitment that is not a valid Pecunia commitment is ignored |
| Score | The score-v1 final score (scoring-specification.md) |

Validators keep only aggregate results and never publish per-document results.

## 6. Ranking and weights (`pecunia/weights.py`)

This section is contract-v1.1's. Under contract-v1.3 see [weekly.md](weekly.md) §5 and §6.

1. **Order.** Submissions rank by the first block at which their hotkey committed that package; at the same block, the hotkey whose ss58 address sorts first counts as earlier. A hotkey keeps a package's first block while it holds the package: as its current commitment, under a new commitment of the same package (a new repo, say), or as a ghost (rule 5). A package it dropped and commits again later ranks at its new block, and so does a commitment whose repo was private, gated or missing when first read (section 2). A new package, even the same weights with another `lora_alpha`, is a new submission with its own block.
2. **Records only.** A submission is a record if its final score beats the base model's, and every earlier submission's, by more than `first_mover_margin` (0.015). Earlier submissions include unpaid ones: copies, and replaced records still in the ranking (rule 5). A copy of the leader, even with its weights nudged so the hash differs, has to beat the original by the margin, which a mere copy almost never does.
3. **Copies.** The first hotkey to commit a set of weights owns them, by the commitments' blocks on chain; validators note this when they read a commitment, even one they cannot evaluate this round, and remember it for good. The same weights file committed by any other hotkey is never paid, and where the owner is in the ranking with that package, an exact copy of it is not ranked at all: it is the owner's package, with the owner's score. The owner then ranks from the earliest block any of them had. That matters when the owner's repo could not be read at first (section 2): a copy committed before the owner was read would otherwise rank ahead, and the owner would have to beat its own package by the margin. An altered copy made in that time is refused once the owner's package is downloaded (below). A validator can only note commitments it reads: one replaced within minutes, before any of its reads, is never noted. An altered copy is refused: before a package is evaluated, validators compare its weights with those of the packages other hotkeys committed earlier (`pecunia/duplicates.py`). A package that copies them, re-saved, rescaled, re-factored, padded, with noise added or mixed from several of them, is not evaluated and scores nothing. A hotkey may build on its own earlier packages.
4. **Paid for the improvement.** Each record's weight is its score minus the best score before it (the base model's, for the first record), normalised so the weights sum to 1. The improvements add up to at most the best score minus the base model's (a submission that raises the best score by no more than the margin is not a record, and its gain is paid to no one), so splitting one model into a staircase of weaker versions across hotkeys earns nothing extra.
5. **Replaced and departed records.** When a hotkey stops holding a record (it commits another package, its new commitment scores nothing for the round or is not a valid commitment, or it leaves the subnet), the record stays in the ranking as a *ghost* while another hotkey holds a package it first committed during the record's time, or has a ghost from then. A record here is one in the last complete ranking, or one among the scores of the round so far. A ghost is scored every round, paid to its hotkey while that hotkey is registered, and otherwise only raises the bar; a round in which it cannot be scored does not end it, and committing its package again makes it a current submission once more. Without ghosts, a copy made while the record was current would rank as the original once it was gone. The protection has limits. Once no rival from the record's time remains, a copy committed later is judged against the current field only, so if the record's miner replaced it with something worse, or left, the copy can earn what the record had over that field. And a submission replaced before a validator ever read and scored it never becomes a ghost there. A record counts here if it was one in the last complete ranking or in any ranking since.
6. **Waiting submissions.** A hotkey whose new commitment is not read yet is judged by the package it holds until it is. A submission waits while its package is being retried or evaluated, and so does a ghost not yet scored this round, and a hotkey's first commitment from the end of its grace period until it is read (unless its repo is not readable yet: it will rank from when it is read, so it holds nothing back). While anything waits, the weights of the last complete ranking stay, for the hotkeys still registered: whether a later submission is a record depends on what is still waiting. Once read, a submission over its hotkey's cap waits for the next round and holds nothing back. A validator with no complete ranking yet (its first pass, or a new `--state-dir`) instead pays the records ranked before the first waiting submission.
7. **No records.** If no record is paid (none beats the base model, or the only ones belong to departed hotkeys or to copies) and nothing waits, the weights of the last complete ranking that paid a record stay, for the hotkeys still registered; if none of them is, no weights are set. No weight ever goes to the subnet owner's uid.
8. **When.** Validators recompute the weights after every evaluation and set them whenever the chain's rate limit allows.

Every new commitment, even of the same adapter, resets its block on chain. Validators that saw the first commitment remember its block, but one that did not ranks the submission by the new block. Re-commit only for a new adapter.

## 7. Versioning

Any change to `contract.json`, the prompt or the scorer is a new version, announced before the round or week that uses it. Miners should retrain or re-check their adapters when the base model or the prompt changes.

## 8. Open points

- **Base model:** pinned to `Qwen/Qwen3-VL-8B-Instruct` at `base_revision` until the subnet publishes its own base checkpoint; `module_shapes` and `num_layers` change with it.
- **network and netuid:** the contract names the subnet it runs on. `--network` and `--netuid` override them only together.
- **Validator capacity under contract-v1.3:** each pack runs the week's exam, and a hotkey's best so far as many confirmation documents. The fee and the daily limit bound the queue, and a week waits at most 12 hours past its settle time for packs not run yet ([weekly.md](weekly.md) §6).
- **Validator capacity under contract-v1.1:** every round, a validator evaluates every current submission and every ghost. One evaluation takes minutes for a normal adapter and at most `max_seconds_per_evaluation` (30 minutes), so the number of miners one GPU can serve per round is bounded, and a few dozen hotkeys committing adapters that use up their whole budget could fill a round on purpose. The time budgets are placeholders until the reference hardware is fixed.
- **The private datasets folder:** scores depend on its schema and quality checks, which are private to the subnet owner. Validators log their hashes in every report and start the round over when they change (after a restart), but the contract does not pin them.
- **Several validators:** the hidden benchmark is local to one validator. Sharing it with more validators without leaking it is still open.
