"""Reference LoRA / QLoRA training for Pecunia miners.

Trains an adapter on a training pool in the pecunia-datasets layout (manifests, page images, OCR,
annotations). Every example is built with pecunia.prompt exactly as validators build their inputs,
and the result is a package that passes `python neurons/miner.py check`.

  python training/train_lora.py --pool /data/public/manifests/train.jsonl \
      --model-dir /models/Qwen3-VL-8B-Instruct --out ./adapter [--qlora]

Linux with an NVIDIA GPU: about 40 GB for bf16 LoRA, 24 GB with --qlora. Install
`pip install -e ".[train]"` in its own virtual environment, because the validator's vLLM pins other
versions of torch and transformers. Tested versions: torch 2.15, transformers 5.22, peft 0.21,
trl 1.17, bitsandbytes 0.50, datasets 5.1. This is a starting point; data, curriculum and
hyperparameters are where miners compete.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import secrets
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runs from a checkout without installing

from pecunia import benchmark, contract as contracts, prompt  # noqa: E402
from pecunia.adapter import OPTIONAL, REQUIRED, check  # noqa: E402
from pecunia.inference import model_revision  # noqa: E402

PACKAGE_FILES = set(REQUIRED) | set(OPTIONAL)
PROJECTIONS = 7  # q, k, v, o, gate, up, down — one pair of LoRA weights each


def cache_stem(document_id: str) -> str:
    """A single path segment for a document id, stable when the id itself is not a safe filename."""
    if re.fullmatch(r"[A-Za-z0-9._-]{1,120}", document_id):
        return document_id
    digest = hashlib.sha256(document_id.encode()).hexdigest()[:12]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", document_id).strip("._")[:40]
    return f"{safe}_{digest}" if safe else digest


def rows(documents, contract, page_dir: Path):
    """TRL prompt/completion rows. Pages are resized once, as validators resize them, and cached on disk."""
    page_dir.mkdir(parents=True, exist_ok=True)
    for document in documents:
        request = prompt.build(document, contract.max_pages)
        images = []
        for number, path in enumerate(request.images, 1):
            # The folder outlives --out. A page replaced in the pool, or another pixel limit, must not be trained
            # on from an older run's copy, so the name carries what the copy was made from.
            stat = Path(path).stat()
            made_from = f"{stat.st_size}:{stat.st_mtime_ns}:{contract.max_image_pixels}"
            cached = page_dir / (f"{cache_stem(document.id)}_p{number}_"
                                 f"{hashlib.sha256(made_from.encode()).hexdigest()[:12]}.png")
            if not cached.exists():
                prompt.load_image(path, contract.max_image_pixels).save(cached)
            images.append(str(cached))
        # A plain-string user message makes TRL put one image slot per image before the text,
        # the same order the validator's engine uses.
        yield {"images": images,
               "prompt": [{"role": "system", "content": request.system}, {"role": "user", "content": request.text}],
               "completion": [{"role": "assistant", "content": prompt.ground_truth_json(document.gt)}]}


def prepare_output(out: Path) -> None:
    """An empty folder. A previous package left in --out would be uploaded mixed with this one."""
    if out.exists() and not out.is_dir():
        sys.exit(f"{out} is a file; --out must be a new folder")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty. Use a new folder so this run is not mixed with an older package")
    out.mkdir(parents=True, exist_ok=True)


def require_revision(model_dir: Path, contract) -> None:
    """Refuse a local base model whose recorded Hugging Face commit is not the one the contract pins."""
    found = model_revision(model_dir)
    if contract.base_revision and found and found != contract.base_revision:
        sys.exit(f"{model_dir} holds {contract.base_model} at {found}, but the contract pins "
                 f"{contract.base_revision}: download that revision")
    if contract.base_revision and not found:
        print(f"warning: cannot tell which revision {model_dir} holds; it must be {contract.base_revision}")


def require_pool(documents) -> None:
    missing, without = benchmark.inspect_pool(documents)
    if missing:
        sys.exit(f"{len(missing)} page or OCR files of the pool are missing, for example {missing[0]}")
    if without:
        print(f"warning: {without} of {len(documents)} documents have no OCR text; "
              "validators will score against the pool's OCR, so run scripts/preprocess_ocr.py first")


def language_modules(model, contract) -> list[str]:
    """Module names the contract allows this base model to adapt."""
    pattern = re.compile(contract.lora_module_pattern)
    return [name for name, _ in model.named_modules() if pattern.fullmatch(name)]


def save_package(model, out: Path, contract) -> dict:
    """Write the PEFT adapter, drop anything check() would reject, and return the check summary."""
    model.save_pretrained(out)
    for path in list(out.iterdir()):
        if path.name in PACKAGE_FILES:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    return check(out, contract)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pool", nargs="+", required=True, help="manifest .jsonl files of the training pool")
    parser.add_argument("--model-dir", required=True, help="local copy of the contract's base model")
    parser.add_argument("--out", default="adapter", help="empty folder for the adapter package")
    parser.add_argument("--contract", default=str(contracts.DEFAULT_PATH))
    parser.add_argument("--qlora", action="store_true", help="load the base model in 4 bits (NF4)")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--accumulation", type=int, default=8, help="gradient accumulation steps (batch size is 1)")
    parser.add_argument("--seed", type=int, help="seed of the adapter's first weights and of training; a new one "
                                               "each run unless given")
    args = parser.parse_args(argv)
    if args.seed is not None and not 0 <= args.seed < 2 ** 32:
        parser.error("--seed must be from 0 to 2**32 - 1")

    import torch
    from datasets import Dataset, Image as ImageFeature, List as ListFeature
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    contract = contracts.load(args.contract)
    if not 1 <= args.rank <= contract.max_lora_rank:
        parser.error(f"--rank must be from 1 to {contract.max_lora_rank}")
    out = Path(args.out)
    prepare_output(out)
    require_revision(Path(args.model_dir), contract)
    documents = benchmark.load_pool(args.pool)
    if not documents:
        sys.exit("the pool has no annotated documents")
    require_pool(documents)
    dataset = Dataset.from_list(list(rows(documents, contract, out.parent / f"{out.name}-pages")))
    dataset = dataset.cast_column("images", ListFeature(ImageFeature(mode="RGB")))
    print(f"{len(dataset)} training examples")

    processor = AutoProcessor.from_pretrained(args.model_dir)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["model.visual", "lm_head"],  # keep the vision tower as validators run it
    ) if args.qlora else None
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
        quantization_config=quantization, device_map={"": 0})
    matched = language_modules(model, contract)
    expected = contract.num_layers * PROJECTIONS
    if not matched:
        sys.exit(f"no module of {args.model_dir} matches the contract's lora_module_pattern; "
                 "this is not the pinned base model")
    if len(matched) != expected:
        print(f"warning: the pattern matched {len(matched)} modules; the contract's model has {expected}")
    print(f"adapting {len(matched)} language-model modules at rank {args.rank}")
    seed = secrets.randbelow(2 ** 32) if args.seed is None else args.seed
    print(f"seed {seed} (--seed {seed} repeats this run)")
    model.name_or_path = contract.base_model  # recorded as base_model_name_or_path in adapter_config.json
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=contract.lora_module_pattern)  # language-model linear layers only
    config = SFTConfig(
        output_dir=str(out.parent / f"{out.name}-checkpoints"), max_length=None,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.accumulation,
        num_train_epochs=args.epochs, learning_rate=args.learning_rate, lr_scheduler_type="cosine",
        warmup_ratio=0.03, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, save_steps=500, save_total_limit=2,
        report_to="none", seed=seed)
    # the default seeds (torch's at start-up, the trainer's 42) are everyone's: without a seed of its own, every run
    # of this script would start its adapter from the same weights
    set_seed(seed)
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=processor, peft_config=lora)
    trainer.train()
    summary = save_package(trainer.model, out, contract)
    print(f"saved {out}: rank {summary['rank']}, {summary['modules']} modules, sha256 {summary['sha256']}")
    print(f"next: python neurons/miner.py check {out}")
    print(f"then: python neurons/miner.py submit {out} --repo <you>/<name> --netuid <netuid>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
