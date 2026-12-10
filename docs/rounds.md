# Rounds (contract-v2)

How the subnet works under [contract-v2.json](../contract-v2.json): when submissions close, what a round's exam is, how packages are scored, who is paid, what is penalised, and how validators agree. This page describes what the code does.

contract-v2 lives beside contract-v1.1 and the weekly contract-v1.2 ([weekly.md](weekly.md)). The contract file a miner or validator is started with decides which one runs. The adapter package, the commitment format, the prompt and the decoding are the same in both ([submission-contract.md](submission-contract.md) §1 to §4).

| | contract-v1.1 (`contract-v1.1.json`) | contract-v2 (`contract-v2.json`) |
| --- | --- | --- |
| Documents | A hidden benchmark on one validator's disk | A public exam per round, opened after the submission deadline |
| Rounds | Counted in blocks; commitments are evaluated as they arrive | On the clock; one deadline and one evaluation per hotkey per round |
| Scorer | score-v1 | score-v2 (§4) |
| Paid for | Beating everything earlier by a fixed margin, on one round | A gain proven on the documents of several rounds (§5) |
| Validators | One | Any number: each publishes a report, and weights come from the median (§7) |

Not built yet: producing exams (the generator, the capture lab), publishing them and sealing the sealed part with a time lock, fetching exams and reports over the network (validators read both from folders), and carrying records from one season to the next. §9 lists them.

## 1. A round

Times are unix seconds as the chain's block timestamps give them, so every validator reads the same clock. With the shipped contract a round is a day:

| Moment | Contract field | Shipped value | What happens |
| --- | --- | --- | --- |
| Deadline | `deadline_seconds` before the exam opens | 23:50 UTC | A hotkey takes part with the commitment it had on chain at the last block up to this moment |
| Exam opens | every `round_seconds`, at `round_offset_seconds` | 00:00 UTC | Validators begin to evaluate |
| Report time | `report_seconds` after the exam opens | 11:30 UTC | Report hashes must be on chain; reports are published from here |
| Settle time | `settle_seconds` after the exam opens | 12:00 UTC | Validators switch to the round's weights |

Rules:

- **The deadline is read from the chain's past.** Validators read the commitments as they stood at the deadline block. A commitment made later waits for the next round, and committing again after the deadline does not remove a hotkey from the round it was in. That holds for a package validators had already copied (next rule): the chain keeps only a hotkey's latest commitment, so one that is replaced within minutes, before it was read, is never read.
- **A validator must hold its own copy of the package before the exam opens.** Validators read each commitment from Hugging Face `publish_grace_blocks` after it was made, as under contract-v1, and then download the package, check it against the contract and keep the copy. Only then does the commitment count as read. A commitment read after the exam opened takes part from the next round. If its repo was private or missing when first tried, it also ranks from the block at which it could be read.
- **The copy is what is evaluated.** So nobody can commit several adapters and publish only the one that turned out well, and taking a repo down after seeing the exam changes nothing.
- **One evaluation per hotkey per round.**
- **A validator's first round is lenient.** A validator starting with a new state has read nothing before the exam opened, so in that one round it counts every commitment made before the deadline that it can read now.
- **Without an exam the last weights stay.** If a round's exam is missing or broken, nothing is evaluated and nobody is penalised.

`python neurons/miner.py status --contract contract-v2.json ...` prints the next deadline and the round a commitment takes part in.

## 2. The exam

An exam is a folder, one per round, that validators read with `--exams`:

```text
<exams>/<round>/
  exam.json        {"exam": "exam-v1", "round": N,
                    "parts": {"open": ["manifests/open.jsonl"], "sealed": ["manifests/sealed.jsonl"]},
                    "qualifier": ["<document id>", ...],
                    "files": {"<path>": "<sha256>", ...}}
  manifests/  pages/  ocr/  annotations/     the pecunia-datasets pool layout
```

- **Parts.** Each exam part carries the share of the exam score the contract gives it (`part_weights`: open 0.4, sealed 0.6), spread evenly over its documents. If a part is absent, the others share everything. A part the contract does not weigh is refused.
- **Anchored on chain.** With `exam_anchor` `"owner"` (shipped), validators evaluate only the exam whose digest the subnet owner's hotkey had committed, as `exam:<round>:<digest>`, when the round's submissions closed: the same snapshot of the chain at the deadline that fixes the entries. An exam swapped on its way to a validator, or on its disk, is not evaluated, and a round without such a commitment is not evaluated at all (the last weights stay). The owner commits it with `python scripts/commit_exam.py --exam <exams>/<round> --netuid N --wallet.name owner ...` after packing the exam. The owner's hotkey also commits its validator's report hashes, and holds one commitment: the script refuses to commit while the hotkey's last report hash must still stand (until that round's report time), and the owner's validator does not commit a late report hash over the next round's exam. This guards the exam on its way, not against the owner; with the generator built (§9), the anchor becomes the sealed part's hash and the seed.
- **Files.** Every manifest, page, OCR and annotation file is listed with its hash. A validator checks all of them before it reads a document and refuses an exam that does not match. `exam.json`'s own hash, the exam's *digest*, names the exam in reports.
- **Qualifier.** About `qualifier_documents` (48) documents that every package runs first. They are drawn as whole lineages (all captures of an invoice together) and in proportion to the parts, from a seed, so everyone has the same ones.
- **Building one.** `python scripts/make_exam.py --round N --out <exams>/N --part open=<manifest> --part sealed=<manifest>` packs pools into an exam folder. Run [scripts/preprocess_ocr.py](../scripts/preprocess_ocr.py) on the pools first.

## 3. Evaluation

1. **The reference first.** The contract's `baseline` names the season's reference adapter (repo, revision and weights hash). With `baseline` null it is the plain base model. The front (§5) starts there.
2. **Then every package.** A package is evaluated once per round whoever committed it, so a copy costs nothing. Packages rank by the first block their hotkey committed them, as under contract-v1, and are evaluated in three groups, each in ranking order:
   1. what the others are measured against: records, ghosts and the fronts of the last ranking (§5);
   2. packages this validator has evaluated in fewer than `evidence_rounds` rounds;
   3. packages that had those rounds and are neither a record nor a front.

   The order changes no score. It decides who goes without one when a round does not fit into its time (point 6): packages that had their rounds and proved nothing, not the newest ones.
3. **The qualifier decides how far a package goes.** A package whose qualifier score is more than `qualifier_gap` (0.05) below the best qualifier score so far among the packages ranked before it stops there. It could not become a record. Records and ghosts always run the whole exam.
4. **Budgets are those of contract-v1:** `max_new_tokens`, `max_seconds_per_document` and `max_seconds_per_evaluation`. An answer cut off by a limit scores what its text scores (usually nothing), and is counted (§6).
5. **Evaluation runs from the validator's copies** under `<state-dir>/packages/`, never from Hugging Face. A record can still be measured after its repo is gone.
6. **It stops in time for the report.** A validator at work before the report time stops when the next package could no longer be finished before it, judged by the longest evaluation of the pass. What is left has no score in that round. A validator that starts after the report time evaluates everything; its report is then too late for the others, but not for itself. It reads new commitments between its evaluations, so that catching up does not cost the next round its entries.
7. **An evaluation that fails for no fault of the adapter** (out of memory, for example) is tried again in the next pass, three times in all, before the package goes without a score for the round.

## 4. Scoring (score-v2)

Every comparison rule of [score-v1](scoring-specification.md) (§2 to §7 there) stays. What changes is what is counted.

| Category | Weight | Measures |
| --- | --- | --- |
| `line_items` | 25% | As score-v1 |
| `straight_full` | 20% | 1 if the whole document could be posted untouched, else 0 (below) |
| `header` | 15% | As score-v1 |
| `vat` | 10% | As score-v1 |
| `straight_core` | 10% | 1 if the header could be posted untouched, else 0 (below) |
| `worst_capture` | 10% | The lowest score among the captures of the same invoice in the exam |
| `math` | 5% | As score-v1 |
| `json` | 5% | As score-v1 |

- **Straight-through, core.** Document type, invoice and order numbers, dates, currency, both tax ids, `prices_include_tax` and every header amount are right by their score-v1 comparison, or null on both sides. Both party names score ANLS 0.9 or more. The tax breakdown matches entry for entry. A value where the document prints none fails it. Addresses, countries and payment terms are scored in `header` but are not part of it.
- **Straight-through, full.** Core, and the answer has as many line items as the document, each paired with one whose quantity, prices, rate and totals are exact and whose description scores ANLS 0.8 or more.
- **Worst capture.** Documents that are captures of one invoice (the same lineage root: its PDF, a scan, a photo) each get the lowest score among them as a category. A document that is the only capture of its invoice has no such category, and its other weights scale up.
- **Document score** = the weighted mean of the categories that apply. **Exam score** = the mean of the document scores, weighted by the document weights of §2.
- **No benchmark-level categories.** score-v1's generalization and speed are gone. Balance comes from the exam's make-up, and time is a hard limit. Slices (language, capture, difficulty, document type, pages, part) are only reported.

`python neurons/miner.py evaluate <adapter> --contract contract-v2.json --exam <exams>/<round> --model-dir <base model>` scores an adapter on a past exam exactly as validators do.

## 5. Records and weights (weights-v2)

Order, ownership of weights, copies and ghosts work as in [submission-contract.md](submission-contract.md) §6 rules 1, 3 and 5. What decides the pay is new.

| Step | Rule | Contract fields (shipped) |
| --- | --- | --- |
| Ranked | Only submissions with a score in this round's results. One that was not evaluated is neither paid for the round nor in anyone's way | |
| Evidence | Two packages are compared on every document both were scored on in the last rounds. Δ is the weighted mean difference. SE is its standard error over invoices, not documents: the captures of one invoice count as one piece of evidence | `evidence_rounds` (7) |
| Front | Walking the submissions in commitment order, the front starts as the reference. A submission with Δ above zero against the front becomes the new front, paid or not | |
| Record | A submission is a record if Δ − `record_confidence` × SE > `record_margin` against the front it met, on at least `qualifier_documents` shared documents. A record of the round before stays one while its Δ stays above zero | 2.33 (99% one-sided), 0.002, 48 |
| Credit | ln((1 − front's mean score) / (1 − its own)) on the shared documents, means capped at 0.99: the share of the remaining error it removed | |
| Freshness | A credit counts in full in the round it is first earned, then halves every `credit_half_life` rounds, never below `credit_floor` of itself | 14, 0.2 |
| Payout | Paid records share all of the miner weight in proportion to credit × freshness | |

- **Paid** means: the hotkey is registered and was the first to commit those weights. A record that is not paid still raises the bar. An exact copy of a package is not ranked while the owner of its weights is in the ranking with it, and the owner ranks from the earliest block any of them had, so a copy committed while the owner's repo was still unread does not stand in the owner's way.
- **A package is paid for what it adds.** Its credit is measured against the front it met, which may be someone else's record. Credits along a chain of records add up to the credit of the last one against the reference, so one model split over several hotkeys earns the same.
- **A record stays the bar for the season.** When its hotkey commits something else or leaves, the record stays in the ranking as a ghost, scored from the validator's copy every round. A re-saved copy of it is therefore measured against it and is not a new record, and a record's age cannot be reset by committing it again.
- **No paid record:** the weights of the last round that paid one stay, for the hotkeys still registered; if none is, no weights are set. No weight ever goes to the owner's UID.
- **Weights are sent every pass** once a round is settled, and the weights of the round before stay until then.

## 6. Penalties

| Layer | What is penalised | Cost |
| --- | --- | --- |
| Document | Output that is not a JSON object; an answer cut off by the token or time limit; a value the document does not print; a missing or an extra line; a code fence around the answer | Points on that document. An invented value costs as much as a missing one, and ends straight-through |
| Round | A package that breaks the contract; files that do not match the commitment; a package no validator could copy before the exam opened | No score in that round. A package that was merely not there in time takes part in the next round |
| Hotkey | Strikes (below) | `strikes_for_cooldown` (2) strikes within `strike_rounds` (7) rounds start a cooldown: for `cooldown_rounds` (3) rounds the hotkey's new packages are not evaluated |
| Copy | A package that copies one another hotkey committed earlier: rescaled, re-factored, padded, with noise added or mixed from several | Never evaluated, in any round; scores nothing |
| Pay | A copy of another hotkey's weights; a package not proven better than the front | Never paid; paid nothing |

Strikes:

| Reason | When |
| --- | --- |
| `package` | The package breaks the contract, or the files at the committed revision are not the ones the commitment names (a replayed commitment, for example) |
| `rejected` | The inference engine could not load the adapter |
| `runaway` | More than `runaway_share` (10%) of its answers were cut off by the token or time limit |

- **`package` and `rejected` are faults of the commitment.** It is struck once, and it is out, without being fetched or run again, until the hotkey commits something else.
- **`runaway` is struck in every round it happens.** With the shipped numbers a package that keeps running away is evaluated in two rounds, sits out three, and so on.
- A cooldown does not touch records the hotkey already holds: they are still scored and paid, and a record is not struck.
- **Never a strike:** a Hugging Face outage, a failure that lasted too long, an HTTP reply nobody planned for, a problem on the validator's machine, an engine error after the adapter was loaded, a repo published late, an honest but weak adapter, and anything that happens to a ghost. A read that failed for one of these reasons is tried again in the next pass.

Strikes and cooldowns are in every validator's report, and `miner.py status --reports <folder>` shows a hotkey its own.

## 7. Reports and results

1. **Report.** When a validator has evaluated the round it writes `<state-dir>/reports/<round>.json`: the score of every package on every document it ran, what happened to each package and its exam score on those documents, the entries as it ranked them, its ledger of record ages, and its strikes and cooldowns. Scores are rounded to six decimals and the JSON is canonical, so a report has one hash.
2. **Commit.** It commits `report:<round>:<sha256>` on chain with its hotkey.
3. **Publish.** From the report time it publishes the report (`--reports <folder>`/`<round>/<hotkey>.json`).
4. **Results.** At the settle time each validator collects the reports whose hash was on chain by the report time, from hotkeys with a validator permit or the owner's UID. A report must match its hash, name the exam's digest, and name the hotkey that committed the hash, so a report republished under another hotkey is refused. The round's results are the stake-weighted median of the published scores, per package and document. A score becomes a result only if half of the stake behind all the reports stands on each side of it; validators that did not run a document count as silent. So a validator with less than half of the stake can never decide a score alone, not even for what the others left out.
5. **Dispute.** A validator whose own scores of a package differ from the results by more than `dispute_tolerance` (0.02, weighted mean absolute difference) logs a dispute and uses its own scores for that round.
6. **Weights** are computed from the results of the last `evidence_rounds` rounds (§5).
7. **Late reports and late validators.** A report that is published after a validator settled settles the round again on that validator's next pass. A validator that evaluated a round but was down at its settle time publishes and settles it when it comes back, before the next round.
8. **Record ages.** A validator that meets a record it has no age for (a new validator, or one with a new state) takes the age the other reports give it, if half of the stake behind all the reports stands on each side of that age, as for a score. Otherwise the record counts from this round.

A validator started with `--audit` runs one random part of the exam (`audit_share`, 10%, whole lineages) for every package instead of everything. The part is drawn from a secret in its state, so nobody else can know it beforehand. Its report covers that part, its dispute check works on it, and its weights come from the results.

## 8. Running it

Miner (the commands of the [miner guide](miner-guide.md), with the contract named):

```bash
python neurons/miner.py submit ./adapter --repo you/pecunia-a1 --contract contract-v2.json --netuid N \
    --wallet.name miner --wallet.hotkey default
python neurons/miner.py status --contract contract-v2.json --netuid N --wallet.name miner --wallet.hotkey default \
    --reports /data/reports
python neurons/miner.py evaluate ./adapter --contract contract-v2.json --exam /data/exams/20778 \
    --model-dir models/Qwen3-VL-8B-Instruct
```

Validator:

```bash
python neurons/validator.py --contract contract-v2.json --netuid N --wallet.name validator --wallet.hotkey default \
    --exams /data/exams --reports /data/reports --model-dir /models/Qwen3-VL-8B-Instruct
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--exams` | required | Folder with one exam per round, `<round>/exam.json` |
| `--reports` | `<state-dir>/published` | Folder of published reports, shared by the validators |
| `--audit` | off | Run a random part of each exam and check the round's results with it |
| `--state-dir` | `~/.pecunia/validator/<network>-<netuid>-rounds` | State. The two contracts never share one, and a new base model needs a new one |
| `--signer`, `--check-endpoint` | none | As for contract-v1 ([validator guide](validator-guide.md) §8): the hotkey in another process, and a second node that must agree on the chain's past |

The other options are those of the [validator guide](validator-guide.md) §4.

- **Keep the validator running through the deadline and the exam's opening.** Only commitments it copied before the exam opened take part in a round.
- **Disk.** It keeps one copy of every package miners currently hold, and of every record. A rank-64 adapter in bf16 is about 350 MB, so a full subnet is on the order of 100 GB.
- **Chain node.** A round opens by reading the subnet as it stood at the deadline block, and settles by reading it as it stood at the report time (once: the answer is kept with the round). A validator that was down for longer than its node keeps old state needs an archive node for those reads; on Finney the SDK falls back to the public archive endpoints.
- **Time.** Every record of the season, held or retired, runs the whole exam in every round, and so does every package that passes the qualifier. With an estimated 5 to 9 minutes for a 320-document exam and a minute for the qualifier, a full subnet leaves one GPU about 50 to 85 whole-exam runs between the exam's opening and the report time. When that is not enough, the log says so, and the packages left without a score are those of §3's third group first. Records and ghosts are never skipped for a newer package, and nothing retires a record before the season ends (§9): once they alone fill the time, no new package is scored any more. The number of records a season can collect is bounded by this.

What a validator keeps under `--state-dir`:

| Path | Holds |
| --- | --- |
| `state.json` | What it knows about commitments, records, ghosts, strikes and the round under way |
| `rounds/<round>/own/<package>.json` | Its own scores of one package, per document |
| `rounds/<round>/results.json` | The round's results and the exam's document weights; kept for `evidence_rounds` rounds |
| `reports/<round>.json` | Its report; kept as long as that round's results are |
| `packages/<package>/` | Its checked copy of every package that is read: what it evaluates |

A dry run without a chain, Hugging Face or a GPU:

```bash
python scripts/make_exam.py --round 1 --out exams/1 --part open=<pool>/manifests/open.jsonl
python scripts/commit_exam.py --exam exams/1 --fake-chain chain.json --wallet.hotkey owner   # before the deadline
python neurons/validator.py --contract contract-v2.json --netuid 1 --exams exams \
    --fake-chain chain.json --local-hub hub/ --echo-engine --once --state-dir /tmp/pecunia-rounds
```

`chain.json` needs the owner as a neuron (`"owner_uid"` and a neuron with that uid and the hotkey `owner`).

The fake chain's clock is 12 seconds per block from 1970, so round 1 opens at block 7,200 and settles at block 10,800.

## 9. Not built yet

| Missing | Until then |
| --- | --- |
| The exam generator and the capture lab | Exams are packed from existing pools with `scripts/make_exam.py` |
| Publishing exams, and the time lock that keeps the sealed part closed until the round opens | The owner copies exam folders to the validators, and the anchor (§2) proves which exam is the round's. Nothing in the code stops an exam from being known early |
| The audit of the open part against the public seed | Validators trust the folder's file list |
| Fetching exams and reports over the network | Both are folders. Several validators need a shared or synced one |
| Seasons: merging the champion into the base model and carrying records over | A new base model needs a new `--state-dir`, and records start again |
| Settling a record for good, so that an old one need not be run again every round | Every record of the season costs each validator one whole exam per round (§8, Time) |
| The difficulty controller and the sim-to-real checks | Done by hand from the reports |

## 10. Code

| Path | Role |
| --- | --- |
| [pecunia/contract.py](../pecunia/contract.py) | `ContractV2` and its checks |
| [pecunia/rounds.py](../pecunia/rounds.py) | The clock: deadline, opening, report and settle times |
| [pecunia/exam.py](../pecunia/exam.py) | Reading, verifying and building exam folders; the qualifier |
| [pecunia/scoring.py](../pecunia/scoring.py) | score-v2 after score-v1: `straight_through`, `score_documents_v2`, `exam_mean` |
| [pecunia/weights.py](../pecunia/weights.py) | weights-v2 after contract-v1's: `evidence`, `rank`, `freshness`, `payout` |
| [pecunia/penalties.py](../pecunia/penalties.py) | Strikes and cooldowns |
| [pecunia/report.py](../pecunia/report.py) | Reports, their hash and commitment, the median, disputes |
| [neurons/validator.py](../neurons/validator.py) | `round_step()`: one pass under contract-v2 |
| [scripts/make_exam.py](../scripts/make_exam.py) | Packs pools into an exam |
| [scripts/commit_exam.py](../scripts/commit_exam.py) | The owner commits a round's exam digest |
| [pecunia/signer.py](../pecunia/signer.py), [neurons/signer.py](../neurons/signer.py) | The signer that holds the hotkey |
