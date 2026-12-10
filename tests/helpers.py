"""Shared test fixtures: synthetic adapters and a tiny benchmark pool."""
from __future__ import annotations

import json
import struct
from math import prod
from pathlib import Path

from PIL import Image

from pecunia import contract as contracts, workspace  # noqa: F401  workspace: finds pecunia-datasets
from pecunia.adapter import DTYPE_BYTES
import qc  # noqa: E402

CONTRACT = contracts.load(contracts.V1_PATH)
EXAMPLES = qc.SCHEMA_DIR / "examples"
MODULES = [f"model.language_model.layers.{i}.{name}" for i in range(2) for name in ("self_attn.q_proj", "mlp.down_proj")]


def write_safetensors(path: Path, tensors: dict, fill: int = 0) -> None:
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = prod(shape) * DTYPE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes([fill]) * offset)


def make_adapter(folder: Path, rank: int = 8, modules=MODULES, fill: int = 0, **config) -> Path:
    """A PEFT-style LoRA package shaped for the contract's base model; `fill` changes the weights (and the hash)."""
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for module in modules:
        in_features, out_features = CONTRACT.module_shapes.get(".".join(module.split(".")[-2:]), (64, 64))
        tensors[f"base_model.model.{module}.lora_A.weight"] = ("BF16", (rank, in_features))
        tensors[f"base_model.model.{module}.lora_B.weight"] = ("BF16", (out_features, rank))
    write_safetensors(folder / "adapter_model.safetensors", tensors, fill)
    settings = {"peft_type": "LORA", "r": rank, "lora_alpha": 2 * rank, "bias": "none",
                "target_modules": ["q_proj", "down_proj"], "task_type": "CAUSAL_LM",
                "base_model_name_or_path": CONTRACT.base_model} | config
    (folder / "adapter_config.json").write_text(json.dumps(settings), encoding="utf-8")
    return folder


def make_pool(root: Path) -> Path:
    """A pool with the schema examples as documents, one page image each; returns the manifest path."""
    for sub in ("pages", "annotations", "manifests"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    lines = []
    for example in sorted(EXAMPLES.glob("*.json")):
        doc_id = example.stem.replace("_", "-")
        (root / "annotations" / f"{doc_id}.json").write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        Image.new("RGB", (1654, 2339), "white").save(root / "pages" / f"{doc_id}_p1.png")
        gt = json.loads(example.read_text(encoding="utf-8"))
        lines.append(json.dumps({
            "document_id": doc_id, "dataset_version": "test", "schema_version": "invoice-v1", "split": "hidden",
            "source": "test", "source_record_id": None, "license": "proprietary", "origin": "synthetic",
            "parent_document_id": None, "augmentation": [], "language": "de", "country": None,
            "document_type": gt["document_type"], "page_count": 1, "is_multi_page": False, "has_line_items": True,
            "has_tax": True, "difficulty": "easy", "supplier_key": None, "template_key": None,
            "original_path": f"pages/{doc_id}_p1.png", "original_sha256": "0" * 64,
            "page_paths": [f"pages/{doc_id}_p1.png"], "ocr_paths": [], "annotation_path": f"annotations/{doc_id}.json",
            "annotation_levels": ["document", "field", "line_item", "financial"], "known_exceptions": []}))
    manifest = root / "manifests" / "test.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


CONTRACT_V2 = contracts.load(contracts.V2_PATH)


def make_exam_pools(root: Path, prefix: str = "", copies: int = 4, sealed: int = 2) -> dict:
    """Pools for an exam: every schema example `copies` times, the first `sealed` copies in the sealed part and
    the rest in the open part. Returns {part: [manifest path]}. Document ids are <prefix><example>-<copy>."""
    for sub in ("pages", "annotations", "manifests", "ocr"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    lines = {"open": [], "sealed": []}
    for example in sorted(EXAMPLES.glob("*.json")):
        gt = json.loads(example.read_text(encoding="utf-8"))
        for copy in range(copies):
            doc_id = f"{prefix}{example.stem.replace('_', '-')}-{copy}"
            (root / "annotations" / f"{doc_id}.json").write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
            Image.new("RGB", (64, 96), "white").save(root / "pages" / f"{doc_id}_p1.png")
            (root / "ocr" / f"{doc_id}_p1.json").write_text(json.dumps(
                {"engine": "test", "width": 64, "height": 96, "blocks": [{"label": "text", "bbox": [0, 0, 1, 1],
                                                                          "text": doc_id}]}), encoding="utf-8")
            lines["sealed" if copy < sealed else "open"].append(json.dumps({
                "document_id": doc_id, "dataset_version": "test", "schema_version": "invoice-v1", "split": "exam",
                "source": "test", "source_record_id": None, "license": "test", "origin": "synthetic",
                "parent_document_id": None, "augmentation": [], "language": example.stem[:2], "country": None,
                "document_type": gt["document_type"], "page_count": 1, "is_multi_page": False, "has_line_items": True,
                "has_tax": True, "difficulty": "easy", "supplier_key": None, "template_key": None,
                "original_path": f"pages/{doc_id}_p1.png", "original_sha256": "0" * 64,
                "page_paths": [f"pages/{doc_id}_p1.png"], "ocr_paths": [f"ocr/{doc_id}_p1.json"],
                "annotation_path": f"annotations/{doc_id}.json",
                "annotation_levels": ["document", "field", "line_item", "financial"], "known_exceptions": []}))
    manifests = {}
    for part, found in lines.items():
        if found:
            path = root / "manifests" / f"{part}.jsonl"
            path.write_text("\n".join(found) + "\n", encoding="utf-8")
            manifests[part] = [path]
    return manifests


def make_exam(exams_root: Path, round_index: int, contract=CONTRACT_V2, copies: int = 4, sealed: int = 2) -> Path:
    """An exam folder for the round, built from the schema examples; returns <exams_root>/<round>."""
    from pecunia import exam as exams
    pools = make_exam_pools(exams_root / f"pools-{round_index}", f"r{round_index}-", copies, sealed)
    out = exams_root / str(round_index)
    exams.build(out, round_index, pools, contract.qualifier_documents)
    return out


def encode(array, dtype: str) -> bytes:
    """A numpy array as the bytes of a safetensors tensor of `dtype`; BF16 is rounded to the nearest."""
    import numpy as np
    values = np.ascontiguousarray(array, dtype=np.float32)
    if dtype == "F32":
        return values.astype("<f4").tobytes()
    if dtype == "F16":
        return values.astype("<f2").tobytes()
    bits = values.view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()


def lora_package(folder: Path, modules: dict, alpha: float = 16, dtype: str = "BF16", fill: int | None = None,
                 **config) -> Path:
    """A package from {module: (B, A)} numpy arrays. `fill`, if given, becomes the file's last byte (the top byte of
    the last weight), which tells packages apart as make_adapter's fill does."""
    folder.mkdir(parents=True, exist_ok=True)
    header, data, offset = {}, [], 0
    for module, (b, a) in modules.items():
        for part, array in (("A", a), ("B", b)):
            raw = encode(array, dtype)
            header[f"base_model.model.{module}.lora_{part}.weight"] = {
                "dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(raw)]}
            data.append(raw)
            offset += len(raw)
    weights = bytearray(b"".join(data))
    if fill is not None:
        weights[-1] = fill
    blob = json.dumps(header).encode()
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(weights))
    settings = {"peft_type": "LORA", "r": next(iter(modules.values()))[1].shape[0], "lora_alpha": alpha,
                "bias": "none", "target_modules": sorted({m.rsplit(".", 1)[-1] for m in modules}),
                "task_type": "CAUSAL_LM", **config}
    (folder / "adapter_config.json").write_text(json.dumps(settings), encoding="utf-8")
    return folder


def random_lora(seed: int, rank: int = 8, modules=MODULES) -> dict:
    """{module: (B, A)}: a random update of each module, as numpy arrays, the way one training run might differ
    from another."""
    import numpy as np
    rng = np.random.default_rng(seed)
    found = {}
    for module in modules:
        in_features, out_features = CONTRACT.module_shapes[".".join(module.split(".")[-2:])]
        found[module] = (rng.standard_normal((out_features, rank)).astype(np.float32) * 0.01,
                         rng.standard_normal((rank, in_features)).astype(np.float32) * 0.01)
    return found
