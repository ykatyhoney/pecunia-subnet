# Development

## Code layout

| Path | Role |
| --- | --- |
| [README.md](../README.md) | Public entry point |
| [contract.json](../contract.json) | Contract published with the repo: contract-v1.3, the weekly competition ([weekly.md](weekly.md)) |
| [contract-v1.1.json](../contract-v1.1.json) | The earlier contract, contract-v1.1 |
| [min_compute.yml](../min_compute.yml) | Hardware for the subnet listing |
| [neurons/miner.py](../neurons/miner.py) | Miner command line |
| [neurons/validator.py](../neurons/validator.py) | Validator: `State`, one pass in `step()` (contract-v1.1) or `week_step()` (contract-v1.3), the loop in `main()` |
| [pecunia/contract.py](../pecunia/contract.py) | `Contract` and `WeeklyContract`; `load()` picks by the file's `version` and refuses any other; `with_exam()` adds the exam's make-up from the owner's exam file; `subnet()` takes the network and subnet from the command line and the contract |
| [pecunia/weekly.py](../pecunia/weekly.py) | contract-v1.3: the week's clock and opening, which documents a week draws, the copy check by answers, the shares |
| [pecunia/prompt.py](../pecunia/prompt.py) | prompt-v1: `SYSTEM`, `build()`, `load_image()` |
| [pecunia/adapter.py](../pecunia/adapter.py) | Package checks from the safetensors header and `adapter_config.json`; the package hash |
| [pecunia/duplicates.py](../pecunia/duplicates.py) | The copy check: sketches of each package's weight changes, compared with earlier packages of other hotkeys |
| [pecunia/commitment.py](../pecunia/commitment.py) | The commit-v1 format and its hotkey-bound hash |
| [pecunia/chain.py](../pecunia/chain.py) | `Chain` interface; `BittensorChain` (bittensor 11.3), `FakeChain`, and `CheckedChain` (two nodes that must agree); paid commitments read from their receipts |
| [pecunia/hub.py](../pecunia/hub.py) | `HfHub` (uploads with huggingface_hub, reads over plain HTTP with httpx) and `LocalHub` |
| [pecunia/inference.py](../pecunia/inference.py) | `Engine` interface; `VLLMEngine` (vLLM 0.33) and `EchoEngine` |
| [pecunia/benchmark.py](../pecunia/benchmark.py) | Loads a pool and samples a round's documents |
| [pecunia/evaluation.py](../pecunia/evaluation.py) | Prompt → engine → score for one adapter: `evaluate()` (contract-v1.1) and `score_week()` (contract-v1.3) |
| [pecunia/scoring.py](../pecunia/scoring.py) | score-v1 and its per-document score-v1.1 |
| [pecunia/weights.py](../pecunia/weights.py) | Records and weights by improvement (contract-v1.1) |
| [pecunia/workspace.py](../pecunia/workspace.py) | Finds the private datasets folder (set by `PECUNIA_DATASETS`) |
| [pecunia/signer.py](../pecunia/signer.py), [neurons/signer.py](../neurons/signer.py) | The signer that holds the hotkey, its client, and a chain that writes through it |
| [pecunia/model_files.py](../pecunia/model_files.py) | Checks the local base model against the pinned revision's file list |
| [requirements/](../requirements/) | Hash-pinned locks: `pip install --require-hashes -r requirements/validator.lock` |
| [tests/](../tests/) | Tests |

## Interfaces and test doubles

The three parts that touch the outside world sit behind small interfaces, each with a stand-in:

| Interface | Real | Stand-in |
| --- | --- | --- |
| `Chain` | `BittensorChain` | `FakeChain`: neurons, commitments, weights and receipts in a JSON file, with a clock |
| Hub (`upload`, `publish`, `weights_sha256`, `resolve`, `probe`, `download`) | `HfHub` | `LocalHub`: adapters in a local folder |
| `Engine` | `VLLMEngine` | `EchoEngine`: answers from a function |

The tests run the whole miner and validator against the stand-ins, so they need no chain, no Hugging Face and no GPU. `HfHub`, `BittensorChain` and `VLLMEngine` are also tested against stand-ins for the libraries they call, which checks their own logic but not the libraries. So the real classes still need a live check: a local chain (`docker run --rm -p 9944:9944 ghcr.io/raofoundation/subtensor-localnet:devnet`) and a Linux GPU machine.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests     # uses the private datasets folder (set by PECUNIA_DATASETS), else tests/standin
```

Without the real private datasets folder the tests run against [tests/standin](../tests/standin/pecunia-datasets/README.md), which exists for the tests only. The pytest header names the one in use. A pass against the stand-in does not vouch for the real files.

| File | Covers |
| --- | --- |
| `tests/test_scoring.py` | score-v1, including code fences around crafted whitespace, `NaN` and numeric strings that are not plain numbers |
| `tests/test_package.py` | Adapter checks, shapes for the base model, crafted weights and config files, the commitment format and repo ids |
| `tests/test_weights.py` | Records, unpaid competitors, payment by improvement, staircases of hotkeys |
| `tests/test_neurons.py` | Full miner and validator runs: ranking, copies across rounds, replayed and invalid commitments, re-commits and repo moves, retuned configs, ghosts (replaced, departed, failing, revived, kept by rivals and rivals' ghosts), copies kept private or dropped and committed again, capped commitments, pending and bounded retries, outages of reads or downloads and failures that are not one, evaluations tried again, an exact copy ranked ahead of a late-read owner, commitments and repos the miner refuses to make public, an empty benchmark, local problems, carried-over weights, re-commits that cannot freeze weights, round restarts, the evaluation cap, refused weight updates, uids changing hands, the owner burn, state tied to one chain, dry-run state |
| `tests/test_hub.py` | `HfHub` against a stand-in Hugging Face HTTP API: resolving without the weights, verification, size limits, README metadata ignored, which failures are retried, local failures, broken, slow and oversized downloads and replies, a server trickling bytes past the deadline, probing a package without downloading it, uploads to new repos only |
| `tests/test_chain.py` | `BittensorChain` against a stand-in SDK: neurons, owner and rate-limit lookups with logged reasons, legacy wallets, custom endpoints |
| `tests/test_inference.py` | `VLLMEngine` against a stand-in vLLM: a dead engine, rejected documents, a batch that fails after it was queued, the time budgets, the pinned base revision |
| `tests/test_signer.py` | The signer: what it does and refuses, the subnet it signs for, a validator that opens no wallet, a read-only chain, the check of the chain's past against a second node |
| `tests/test_model_files.py` | The base model against the Hub's file list: changed, missing and extra files, the cache, paging |
| `tests/test_prompt.py` | prompt-v1: page orientation, transparency and scaling, OCR text |
| `tests/test_benchmark.py` | A round's sample: whole lineages, also through documents without annotations, reproducibility |
| `tests/test_evaluation.py` | The contract's versions against the code's, and running a pool in chunks |
| `tests/test_duplicates.py` | The copy check: rescaled, re-factored, padded, re-saved, noised and merged copies, packages trained apart, the earlier commitment read later, a hotkey's own packages, ten hotkeys copying one package, sketches kept across restarts |
| `tests/test_weekly.py` | contract-v1.3: the week's clock and the shipped contract, the owner's exam file (no week is drawn without it, and a bad one is refused), the opening (closed, before and from the first week, for the miner and the validator), the contract's version and subnet, the week's draw, one document per invoice, a week drawn again when the contract changes, receipts read from each block's events and checked against their hash, the finalized head and block hashes, a node that no longer holds old blocks, packs scored as they come and confirmed, weeks that wait for their packs or settle without those not run in time, the daily limit, copies by weights and by answers, a package submitted again keeping its place, a best pack later found to be a copy, weeks nobody wins, unreadable repos and Hugging Face outages, the miner's paid submit, the command line |

## Versions

| What | Where | Change it when |
| --- | --- | --- |
| contract-v1.3 | `version` in `contract.json`, `WEEKLY_VERSION` in `pecunia/contract.py` | Any contract field changes, except `network`, `netuid` and `first_week` |
| contract-v1.1 | `version` in `contract-v1.1.json` | Any contract field changes |
| prompt-v1 | `prompt_version` in `contract.json`, `pecunia/prompt.py` | `SYSTEM`, `build()` or `load_image()` change |
| score-v1 | `SCORER_VERSION` in `pecunia/scoring.py` | Any scoring rule changes |
| score-v1.1 | `SCORER_V11` in `pecunia/scoring.py` | Any score-v1 rule, or `document_score()`, changes |
| commit-v1 | `pecunia/commitment.py` | The commitment format changes |
| `VERSION_KEY` | `pecunia/__init__.py`, from `__version__` | Every release validators must run |

Validators and `miner.py evaluate` refuse a contract whose `scorer_version`, `prompt_version` or `schema_version` differs from what the code implements (`SCORER_VERSION` for contract-v1.1, `SCORER_V11` for contract-v1.3, `PROMPT_VERSION` in `pecunia/prompt.py`, and the schema's own `schema_version`).

Changes to the contract, prompt or scorer are announced before the round or week that uses them.

## Docs

Docs live in `docs/`, with lowercase, hyphenated file names.
