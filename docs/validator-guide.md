# Validator guide

How to set up and run a Pecunia validator. What it evaluates and how it pays is defined in [weekly.md](weekly.md), [submission-contract.md](submission-contract.md) and [scoring-specification.md](scoring-specification.md).

This guide describes contract-v1.3 (`contract.json`), the weekly competition of [weekly.md](weekly.md), and the earlier contract-v1.1, which runs with `--contract contract-v1.1.json`.

## 1. Requirements

| Item | Need |
| --- | --- |
| Machine | Linux with an NVIDIA GPU of compute capability 8.0 or newer (bf16). 40 GB or more is recommended; 24 GB is tight |
| Python | 3.12 (the lock is resolved for it); 3.11 or newer without the lock |
| Chain | A hotkey registered on the subnet with a validator permit. On mainnet the stake threshold applies (about 1,000 alpha-equivalent) |
| Chain node | Your own subtensor node is recommended: public endpoints allow about one request per second per IP. Under contract-v1.3 it is required, and it must be an archive node, which keeps the state of past blocks: the validator reads the events of every block, from the start of the week on a first start (section 5), far more requests than a public endpoint allows |
| Hugging Face | Nothing: adapters are public, and the validator reads them anonymously over plain HTTP, never sending a token found on the machine. It reads from `HF_ENDPOINT` if that is set, so leave it unset unless it points at a mirror you trust |
| Hidden benchmark | Access to the hidden pool, from the subnet owner |
| Schema | A checkout of pecunia-datasets next to this repo (or set `PECUNIA_DATASETS`) |

## 2. Install

```bash
git clone <pecunia-subnet>
git clone <pecunia-datasets>          # side by side with pecunia-subnet
cd pecunia-subnet
pip install --require-hashes -r requirements/validator.lock   # every dependency pinned, by hash
pip install --no-deps -e .
vllm download-kernels                 # precompiled kernels; without them vLLM compiles them at startup
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
    --local-dir /models/Qwen3-VL-8B-Instruct
```

The revision is `base_revision` in `contract.json`. Download exactly that commit, with `--local-dir`. At start-up the validator hashes every file of the folder the engine may load and compares it with the file list Hugging Face gives for that revision: a changed, missing or extra file (an edited chat template, say) and it refuses to start. The hashes are remembered in `<state-dir>/model-files.json`, so a restart re-hashes only files that changed, and needs no network if none did.

`requirements/validator.lock` pins every package the validator installs, with its hashes, so a hijacked release of one of them cannot reach the machine that holds the hotkey. It is resolved for Linux x86-64 and Python 3.12. After changing `pyproject.toml`, regenerate it from `requirements/`: `uv pip compile ../pyproject.toml --extra validator --generate-hashes --python-version 3.12 --python-platform x86_64-manylinux_2_28 -o validator.lock` (and `miner.lock` with `--extra miner`).

## 3. The hidden benchmark

- **Layout:** the pecunia-datasets layout: `manifests/*.jsonl` plus `raw/`, `pages/`, `ocr/` and `annotations/`.
- **OCR must be included.** Every document needs `ocr_paths`. The pool owner makes the OCR once and ships it with the pool. Validators only read the stored OCR. At start-up the validator stops if any page or OCR file is missing, and warns about documents without OCR.
- **The exam file.** The subnet owner gives each validator, with the pool, the exam file that says what a week's exam is made of. Pass it with `--exam-file`. Under contract-v1.3 the validator does not start without it, or with one that is not of the contract or whose exam is not `exam_documents` long. Keep it as private as the pool: a change to it scores the week again, as a change to the contract does.
- **Enough documents.** Each week's exam and confirmation documents are drawn from the pool as the exam file says ([weekly.md](weekly.md) §3). At start-up the validator checks that the pool can fill them, with page images and OCR, and names what it is short of.
- **Don't edit a pool in use**, except between weeks as below. Page images and OCR files are read again at every evaluation, and a change to them starts the round over at the next pass. Manifests and annotations are read at start-up (under contract-v1.3 also when a manifest file changes, below), so changes to them take effect, and start the round over, when the validator restarts; so do changes to the contract, the netuid and the files of pecunia-datasets. Under contract-v1.3 a week keeps its documents by id: while one of them is missing from the pool that week cannot be scored, and a change to their files or to the contract scores the week again from its first pack. A change to the contract that the week's documents no longer fit draws the week again first.
- **Changing the pool between weeks (contract-v1.3).** The validator reads `--benchmark` and `--past` again at the next pass whenever one of their manifest files is added, removed or changed, so no restart is needed. Give them as patterns in quotes, which the validator expands itself, so that files added later are found. A new week is drawn from `--benchmark` only. `--past` lists the manifests of documents of weeks already drawn that are no longer in `--benchmark`: they are looked up to score those weeks and never drawn, and one whose annotation file is gone is skipped. A pool that changed but cannot be used (a manifest that cannot be read, a document in both lists, missing page or OCR files, too few documents for a week) is not taken, and is read again at every pass until it can be: weeks already drawn go on with the documents read before, and no new week is drawn until then. Write each manifest whole, to a new file renamed into place, after the files it names, so that a pass never reads half of one.
- **Keep it private.** Use access-controlled storage. Never publish its documents, answers, per-document scores or composition. The status heartbeat (section 7) sends a pack's final score only.

## 4. Run

```bash
python neurons/validator.py --wallet.name validator --wallet.hotkey default \
    --benchmark '/data/hidden/manifests/*.jsonl' --exam-file <exam file> --model-dir /models/Qwen3-VL-8B-Instruct
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--netuid` | the contract's (661) | Subnet id. Alone, it must repeat the contract's: another subnet needs `--network` too |
| `--network` | the contract's (`test`) | `finney`, `test` or `local`. Alone, it must repeat the contract's: another network needs `--netuid` too |
| `--chain-endpoint` | the network's | `ws://` or `wss://` address of your own node of that network; under contract-v1.3 required, and an archive node |
| `--wallet.name`, `--wallet.hotkey`, `--wallet.path` | `default`, `default`, `~/.bittensor/wallets` | The validator's wallet |
| `--benchmark` | required | Manifest files of the hidden pool, or patterns in quotes (section 3) |
| `--past` | none | Contract-v1.3: manifest files, or patterns in quotes, of documents of weeks already drawn that are no longer in `--benchmark`; looked up, never drawn (section 3) |
| `--exam-file` | required under contract-v1.3 | The subnet owner's exam file (section 3) |
| `--model-dir` | required | Local copy of the base model at the pinned revision |
| `--state-dir` | `~/.pecunia/validator/<network>-<netuid>-weeks` (contract-v1.3), `<network>-<netuid>` (contract-v1.1) | State file, and scratch space for downloads |
| `--interval` | 300 | Seconds between passes |
| `--once` | off | Run one pass and exit |
| `--dry-run` | off | Evaluate, but don't set weights |
| `--signer` | none | Unix socket of a signer process (`neurons/signer.py`) that holds the hotkey; the validator then opens no wallet file (section 9) |
| `--check-endpoint` | none | A second node: contract-v1.3 uses the chain's past (paid submissions, the block hash that seeds a week's draw) only where both nodes agree |
| `--status-url` | `$PECUNIA_STATUS_URL`, else none | Address of a status service that gets a heartbeat signed by the hotkey every 30 seconds (section 7); use https, since a heartbeat is signed but not encrypted |
| `--contract` | `contract.json` (contract-v1.3) | The contract: `contract-v1.1.json` for the earlier one |

## 5. What a pass does

### Under contract-v1.3

The rules are those of [weekly.md](weekly.md). At start-up the validator checks that its node still serves the events of a block a week old, and stops if it does not (`… the chain node cannot serve block …`); that the pool holds enough documents for a week; and that its state holds no week before the contract's first. While the contract sets no first week, the competition is closed: a pass reads no receipt and settles nothing, and the log says so at start-up. Before the first week starts a pass reads nothing either. Then each pass:

1. **Receipts:** reads the receipts of paid commitments on the contract's channel in every block not read yet, up to the newest finalized block. A first start reads from the start of the week under way (in the first week, from its start), which takes minutes and logs its progress; after a stop it reads on from where it stopped. Each receipt for at least the fee is a pack in the week of its block, and a hotkey's packs past `submissions_per_day` in a UTC day are refused.
2. **The week's documents:** when a week is first needed, it draws the week's exam and confirmation documents from the pool and keeps them by id.
3. **Settle:** settles each week that has closed once every pack it queued is scored, or at the latest 12 hours after its settle time, when packs not run by then score nothing.
4. **Weights:** sets the shares of the last week settled, when the rate limit allows. A validator whose state is new sets none until the week under way settles.
5. **One pack:** takes the first queued pack in the order they were paid. After its grace period it reads the revision's file list and `adapter_config.json`, and refuses a copy of weights another hotkey committed earlier. It downloads the package, checks it against the contract and for altered copies, runs the base model on the week's documents if it has not yet, runs the pack on the exam and, if it is its hotkey's best so far, on the confirmation documents, and deletes the download. Then back to step 1, until no pack is left to try. A pack that has to wait (its grace period, a repo not readable yet, a retry) is tried again 5 minutes later.

Failures, retries and outages are handled as under contract-v1.1 (below), each pack with its own `max_retry_blocks`.

### Under contract-v1.1

1. **Round:** reads the block. A new round (`block // round_blocks`) starts with no results. So does a change, in the middle of a round, to the documents' page and OCR files, and, after a restart, to anything else the scores depend on: manifests, annotations, the contract, the scorer's pecunia-datasets files or the netuid.
2. **Documents:** samples the round's documents with the seed `<contract version>:<netuid>:<round>`.
3. **Base model:** scores it once per round.
4. **Reading commitments:** reads the subnet's neurons and commitments, at the start of the pass and again after every evaluation. For each new commitment at least `publish_grace_blocks` old, it reads the revision's file list and `adapter_config.json` from Hugging Face, checks the weights' hash against the commitment, and so learns the package and which hotkey committed those weights first, without downloading the weights. New commitments are read as soon as they are seen; a repo not readable yet, and a read that failed, are tried again at the start of each pass.
5. **Ghosts:** follows the package each hotkey holds, keeps replaced and departed records as ghosts while a rival from their time remains, and forgets the first blocks of packages no longer held ([submission-contract.md §6](submission-contract.md#6-ranking-and-weights-pecuniaweightspy), rules 1 and 5).
6. **Evaluations:** in ranking order, for each package not yet scored this round (up to `max_evaluations_per_hotkey` per hotkey), and for each ghost, it downloads the two package files into a scratch folder, checks them, runs the engine, scores the outputs and deletes the download.
7. **Copies:** in the ranking, an exact copy of a package never stands before the owner of its weights ([submission-contract.md §6](submission-contract.md#6-ranking-and-weights-pecuniaweightspy), rule 3). Every package is also checked, once it is downloaded and before it runs, against the packages other hotkeys committed earlier (`pecunia/duplicates.py`). One that copies them, rescaled, re-factored, padded, with noise added or mixed from several, is not evaluated and scores nothing. The earlier commitment on chain keeps its package, also when it is read later: a package already scored that turns out to copy it scores nothing from then on, though weights already set for it stay until the validator next sets weights. If the check itself fails, the evaluation waits for the next pass, which downloads and checks the package again; after three failed checks it is evaluated unchecked. Each validator draws its sketches from a secret of its own, so a copy altered to sit right at a threshold can be refused by some validators and not by others.
8. **Weights:** after every evaluation, it recomputes the weights and sets them when the rate limit allows. While a submission is still waiting (section 6 of the contract, rule 6), it sets the weights of the last complete ranking instead, so a pass neither holds weights back nor favours the submissions it happens to score first. A validator with no complete ranking yet (its first pass, or a new `--state-dir`) sets the weights of the records ranked before the first waiting submission. When no record is paid and nothing waits, the last weights that paid one stay, for the hotkeys still registered; with none, no weights are set.

Problems caused by the miner (repo private or gone, hash mismatch, oversized files, bad package) score nothing for the round; a commitment that is not a valid Pecunia commitment (an invalid repo id, say) is ignored, with one log line. Failures that may pass (timeouts, lost connections, HTTP 429 and 5xx) are retried; one scores nothing for the round once it has lasted `max_retry_blocks` blocks, counted from the last outage, and requests of that kind (reads, or downloads) have worked for other submissions since. A pass in which every request of a kind failed may be an outage, or it may be that only broken submissions were left to fetch. The validator finds out by repeating a request that worked before for another commitment (it reads the commitment again, or fetches the first megabyte of weights it downloaded earlier in the round). If that fails too, or there is nothing to repeat, it is an outage: it is logged and the clocks start again, so an outage fails no one. If it works, the failures are the submissions' own and their clocks run on, so a submission that can never be fetched holds back the ranking for `max_retry_blocks` at most, not for good. An evaluation that fails for a reason that does not prove the adapter at fault (out of memory, say) is tried again in the next passes, three times in all, before the package scores nothing for the round; an adapter the engine cannot load scores nothing at once. Problems on this machine (a full disk, an unreadable benchmark file, no usable HTTP setup) never count against a miner: they are retried until fixed. At start-up the validator also refuses a contract whose scorer, prompt or schema version this code does not implement.

## 6. State and privacy

- **`<state-dir>/state.json`** holds this round's results: the base model's and each package's aggregate scores, the commitments that score nothing and why, the retries under way and the records so far. Across rounds it keeps each commitment's package, the package each hotkey holds, the first block of each held or ghosted package, the first hotkey to commit each set of weights, the ghosts, the records and weights of the last complete ranking, commitments that could not be read when first tried, and the last blocks at which a read and a download worked. It never holds per-document results. Keep it private anyway. Under contract-v1.3 it holds the last three weeks instead: each week's documents by id, the base model's scores, every pack with its receipt and status and, once scored, its score and answer digest on every document, the confirmation documents' included, and the last block whose receipts were read. That is per-document detail of the hidden pool: keep it as private as the pool.
- **`<state-dir>/sketches/`** holds a sketch of each package checked for copies, about 130 KB each, drawn from the state's secret; `state.json` lists the packages checked and the copies found. Neither is ever pruned, and every check reads all the sketches: 1,000 packages take about 130 MB.
- **One network, subnet and contract per state.** The file records the network and subnet it belongs to, and the validator refuses to start with another one, or with a state written under another contract. The default `--state-dir` is per network, netuid and contract.
- **Keep `state.json` and `sketches/` across restarts and upgrades.** Without them, re-commits lose their first block, a copy can be paid as the original once the original's owner moves on, and copies of packages read before are no longer found. Under contract-v1.3 a new state starts from the week under way, or from the first week if that is later, and sets no weights until that week settles.
- **Downloads** go to `<state-dir>/tmp` and are deleted after each evaluation.
- **Private by default.** The validator writes everything with permissions for its own user only, and `state.json` is always `0600`: it holds the secret that seeds what nobody else may predict.
- **Disk.** A package is not downloaded if that would leave less than 2 GiB free; the validator logs an error and tries again later, and no miner is blamed. No weights file larger than a valid adapter can be (about 700 MB: every allowed module at rank 64 in F32) is downloaded, whatever `max_adapter_bytes` says.

## 7. Operating

- **Run it under a process manager** (systemd, pm2) that restarts it. If the inference engine fails, the validator exits with code 1, and the restart gives it a fresh engine.
- **Logs:** a line per commitment read (under contract-v1.3, per pack queued or refused, and per week drawn and settled), per evaluation, per submission that scores nothing for the round and why, and per weight update, with aggregate scores and error messages. They carry no document content, but a missing page or OCR file is named by its path, which contains the document id, and failed evaluations log a traceback: keep logs as private as the pool.
- **Status heartbeat:** with `--status-url` (or `PECUNIA_STATUS_URL`) the validator sends a heartbeat to that address every 30 seconds and soon after its state changes. It holds the hotkey, the time, the round, the state (`idle`, `evaluating`, `confirming`, `setting_weights` or `error`), the code's version, the evaluation under way (whose submission, documents done of how many, when it should end) and the last one's result: a submission's final score, never a document's, and never the base model's (its result carries no score). Under contract-v1.3 it also carries the last week settled and each hotkey's paid submissions of the UTC day, up to the contract's `submissions_per_day`. A pack's job and result name the pack by its receipt (`committed_block`, `event`), and its exam result carries its final score. Every pack ends with a result: its exam result, a refusal (`copy` or `over_daily_limit`), or `refused` `failed` when it scores nothing for good for any other reason; a package its hotkey had already had scored that week shows that result again. A confirmation run shows as `confirming`, and its result is never sent. It is made of fixed words, integers and hotkeys only, and signed by the hotkey after the prefix `pecunia-status-v1:` (`pecunia/status.py`). A heartbeat that fails is logged once and replaced by the next; it never slows the validator, and while the signer is setting weights a heartbeat waits for it at most 5 seconds.
- **Upgrades:** weight updates carry the code's `VERSION_KEY`. When the subnet owner raises the chain's `weights_version`, older validators can no longer set weights, so upgrade.

## 8. Security

A validator reads files strangers send it and runs them through a large inference engine, on a machine that can set the subnet's weights. What the code does about that:

- **Nothing a miner sends executes.** Only `adapter_config.json` and `adapter_model.safetensors` are downloaded, both read as data with size limits, and checked against the contract before the engine sees them.
- **The engine reads the validator's files, not the miner's.** It is given a folder with the checked weights and an `adapter_config.json` the validator wrote, holding only rank, `lora_alpha`, `use_rslora` and the adapted modules. No other field a miner sets, and no other file (vLLM would fall back to a pickled `adapter_model.bin` if it found one), reaches it.
- **The engine is offline.** `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, no usage statistics, no plugins.
- **The base model is the pinned one, hashed** (section 2), and so are the dependencies.

What is up to you:

1. **Keep the hotkey out of the validator's process.** Run `neurons/signer.py` as its own user, the only one that can read the wallet, and the validator as another user with `--signer`:

   ```bash
   # as user pecunia-signer (owns ~/.bittensor/wallets, mode 0700); /run/pecunia is group pecunia, mode 0750
   python neurons/signer.py --socket /run/pecunia/signer.sock --wallet.name validator --wallet.hotkey default
   # as user pecunia (in group pecunia, cannot read the signer's home)
   python neurons/validator.py --signer /run/pecunia/signer.sock --benchmark ... --exam-file ... --model-dir ...
   ```

   The signer sets weights and signs status heartbeats, and nothing else. A flaw in the engine can then at worst set wrong weights while it lasts; it cannot take the key.
2. **Contain the validator.** Run it in a container or under a systemd unit with no other network than the chain node, Hugging Face and, with `--status-url`, the status service, a read-only base model and code, and write access to `--state-dir` only: for example `ProtectSystem=strict`, `ReadWritePaths=<state-dir>`, `PrivateTmp=yes`, `NoNewPrivileges=yes`. Never as root: it warns if it is.
3. **Never put the coldkey on this machine.** Only the hotkey is needed, and with a signer only the signer has it.
4. **Use a node you trust**, `--chain-endpoint` your own, and `--check-endpoint` a second one run by someone else: a node that lied about the past could, under contract-v1.3, hide or invent paid submissions, or change a week's documents.

## 9. Dry run without a chain, Hugging Face or a GPU

```bash
python neurons/validator.py --netuid 1 --benchmark '<pool>/manifests/*.jsonl' --exam-file <exam file> \
    --fake-chain chain.json --local-hub hub/ --echo-engine --once --state-dir /tmp/pecunia-dry-run
```

`--fake-chain` reads neurons and commitments from a JSON file, `--local-hub` fetches adapters from a folder, and `--echo-engine` answers with the ground truth instead of running a model. It checks that the pool loads and that its page and OCR files exist; it does not touch the chain, the wallet, Hugging Face or the model. `--echo-engine` and `--local-hub` are refused without `--fake-chain` or `--dry-run`, so a dry run never sets real weights. Its state stays apart from the real validator's: with `--fake-chain` the default `--state-dir` is `~/.pecunia/validator/fake-<netuid>`, and with `--dry-run`, `--echo-engine` or `--local-hub` on a real network it is `~/.pecunia/validator/<network>-<netuid>-dry-run` (with `-weeks` after the netuid under contract-v1.3). Under contract-v1.3 the fake chain's file also lists the receipts of paid commitments, under `paid`.

## Troubleshooting

| Message | Meaning |
| --- | --- |
| `weights not set: the rate limit allows them again in N blocks` | Weights were set recently; a later weighing sets them |
| `weights not set: hotkey … holds no uid on subnet N` | The validator's hotkey is not registered on the subnet |
| `setting weights failed: …` | The chain refused the update, for example for a missing validator permit or too little stake; evaluations go on and the next weighing tries again |
| `no adapter is a paid record; the last weights that paid one stay` | The ranking is complete but no record is paid; the last weights that paid one stay, for the hotkeys still registered |
| `no adapter is a paid record, and no earlier weights stand; no weights set` | No record is paid, and none of the hotkeys paid before is still registered |
| `the ranking is not complete; the last complete weights stay` | Something is still being read, retried or evaluated |
| `no record yet before a submission still waiting; weights unchanged` | Something is waiting, there are no usable complete weights to keep (none yet, or their hotkeys are all gone), and no paid record ranks before the first waiting submission |
| `…; not readable yet: it will count from when it is read` | The commitment's repo is private, gated or missing; it is tried again at the start of each pass |
| `every read failed this pass: treated as an outage` (or `every download`) | Hugging Face, or the path to it, is down: a request that worked before failed as well, or there was none to repeat. Nobody's retry clock runs meanwhile |
| `…: evaluation failed: …; trying again next pass` | Running a package failed without showing the adapter at fault; it waits, like any unscored submission, and is tried three times in all |
| `… Hugging Face answered HTTP 429; retrying next pass` | Rate limited; later passes retry it |
| `…: scores nothing this round: …` | The submission's files break the contract or do not match the commitment, its repo turned private or gone after it was first read, or reading or downloading it kept failing for `max_retry_blocks` while that worked for others |
| `…; a problem on this machine, retrying next pass` | A full disk, an unreadable benchmark file or no usable HTTP setup: fix it; no miner is penalised meanwhile |
| `ignoring the commitment of …: not a valid Pecunia commitment` | That hotkey's on-chain commitment cannot be parsed; its earlier package is dropped |
| `contract-v1.3 needs another release of this code: …` | The contract names a scorer, prompt or schema version this code does not implement: upgrade |
| `… holds the state for …, not …: use another --state-dir` | The state file belongs to another network or subnet |
| `… holds the state of a contract-v1.1 validator: use another --state-dir` (or of another contract) | The state folder was written under another contract |
| `the contract cannot be used: … is contract-v…, and this release of the code runs …` | The contract file and the code are of different releases: use the contract file that came with the code |
| `--netuid … needs --network as well: …` (or `--network … needs --netuid as well`) | Name both to leave the contract's subnet, or neither to use it |
| `the competition is closed: contract-v1.3 sets no first week, so no submission is read and no week settles` | Nothing to do until a contract sets the first week; the validator idles meanwhile |
| `… holds weeks the competition of contract-v1.3 does not open …` | The state holds weeks before the contract's first week: use another `--state-dir` |
| `contract-v1.3 reads paid submissions from the events of past blocks, and the chain node cannot serve block …` | The node keeps only recent state: use an archive node of your own |
| `the pool has too few … invoices for a week: …` | Add the documents the message names |
| `document … of the week is no longer in the pool: put it back, or the week cannot be scored` | A document the week drew is in neither `--benchmark` nor `--past` |
| `the pool on disk changed but cannot be used: …` | A manifest file of `--benchmark` or `--past` changed, and the pool it gives cannot be used (the message says why): weeks already drawn go on; fix the files, and a later pass takes them |
| `week … is not drawn: the pool on disk changed and cannot be used (…)` | A new week started while the pool cannot be used: the pass stops there until the pool is fixed |
| `the week's documents or the contract changed: every score of the week is worked out again` | Their files or the contract changed since the week's scores were worked out |
| `… paid for submission 4 of a day that allows 3: refused, and not refunded` | A pack over the daily limit |
| `… paid for a commitment that names no package: it scores nothing` | The paid text is not a valid commitment, or a second payment of that hotkey in the same block replaced it |
| `week …: N packs were not run before it had to settle; they score nothing` | The queue was longer than the validator could run by 12 hours past the settle time |
| `week … settles after its settle time, …` | The validator was behind: it was down, or the queue was long |
| `week … settled: no hotkey beats the base model by the margin; the last shares stay` | Nobody won the week: the weights of the last week that paid stay |
| `the two chain nodes disagree about …` | The `--check-endpoint` node and the main one disagree about a receipt or a block hash: check both |
| `… holds Qwen/Qwen3-VL-8B-Instruct at …, but the contract pins …` | The model directory holds another revision: download the pinned one |
| `N page or OCR files of the benchmark are missing` | Fix the pool before starting |
| `--exam-file is required` | Under contract-v1.3: pass the exam file that came with the pool (section 3) |
| `the exam file cannot be used: …` | It is missing, or not the exam of this contract: ask the subnet owner for the current one |
| `no exam file is loaded` | Code that draws a week ran without the exam file: pass `--exam-file` |
| Exit with `the inference engine failed` | vLLM or the GPU failed; the process manager should restart the validator |
