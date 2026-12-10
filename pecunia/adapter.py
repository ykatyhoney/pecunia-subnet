"""Checks on a LoRA adapter package, run by miners before submitting and by validators after download.

A package is a folder with adapter_config.json and adapter_model.safetensors (PEFT's
save_pretrained output), plus an optional metadata.json and README.md. The weights file is read
from its safetensors header, and its values only to see that each is a finite number, so the check
needs neither torch nor a GPU, and nothing in the package is ever executed. Every value is
type-checked before it is used, so a crafted package can only ever produce an AdapterError.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
from collections import defaultdict
from pathlib import Path

from .contract import Contract

REQUIRED = ("adapter_config.json", "adapter_model.safetensors")
OPTIONAL = ("metadata.json", "README.md", ".gitattributes")
DTYPE_BYTES = {"F16": 2, "BF16": 2, "F32": 4}
# A value is infinite or NaN when all its exponent bits are set. For each dtype, the bytes of a little-endian value
# that hold exponent bits: the byte's index, and a table that maps a byte to 1 when it has all of them set, else 0.
EXPONENT_BYTES = {dtype: [(index, bytes(int((b & mask) == mask) for b in range(256))) for index, mask in masks]
                  for dtype, masks in {"F16": [(1, 0x7C)], "BF16": [(1, 0x7F), (0, 0x80)],
                                       "F32": [(3, 0x7F), (2, 0x80)]}.items()}
MAX_HEADER_BYTES = 1 << 20   # a full-size LoRA header for this model is about 60 KB
MAX_TENSORS = 4096
MAX_CONFIG_BYTES = 64 << 10
MAX_ALPHA = 1_000_000
MAX_DEPTH = 32               # PEFT configs nest two levels deep
TENSOR = re.compile(r"base_model\.model\.(?P<module>.+)\.lora_(?P<part>[AB])\.weight")
LAYER = re.compile(r"model\.language_model\.layers\.(?P<index>0|[1-9][0-9]{0,4})\.(?P<name>.+)")
# PEFT options vLLM cannot serve, plus per-module ranks, which would break the one-rank rule below.
UNSUPPORTED = ("use_dora", "modules_to_save", "rank_pattern", "alpha_pattern", "layers_to_transform", "lora_bias",
               "layer_replication", "alora_invocation_tokens", "trainable_token_indices", "use_qalora", "use_bdlora")
VLLM_INITS = {"gaussian", "eva", "orthogonal", "mica", "lora_ga"}  # string init_lora_weights vLLM accepts


class AdapterError(ValueError):
    """The package breaks the contract; the message lists the problems found."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_count(x) -> bool:
    return type(x) is int and x >= 0


def short(text: str, limit: int = 100) -> str:
    """The text cut to `limit` characters, with everything but printable ASCII escaped. What is quoted from a
    package (a tensor name, say) ends up in logs, in the validator's state and on a miner's terminal, and must not
    be able to start a new line there or carry a terminal's control codes."""
    cut = text if len(text) <= limit else text[:limit]
    return cut.encode("unicode_escape").decode("ascii") + ("" if len(text) <= limit else "...")


def depth(value) -> int:
    """How deeply lists and objects nest in a parsed JSON value, worked out without recursion."""
    deepest, stack = 0, [(value, 1)]
    while stack:
        value, level = stack.pop()
        if isinstance(value, (dict, list)):
            deepest = max(deepest, level)
            stack += [(v, level + 1) for v in (value.values() if isinstance(value, dict) else value)]
    return deepest


def parse_config(data: bytes) -> dict:
    """adapter_config.json as a dict, or AdapterError if it is too large, nested too deeply or not a JSON object."""
    if len(data) > MAX_CONFIG_BYTES:
        raise AdapterError(f"adapter_config.json is larger than {MAX_CONFIG_BYTES} bytes")
    try:
        config = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise AdapterError(f"adapter_config.json is not valid JSON: {short(str(exc), 200)}") from None
    if not isinstance(config, dict):
        raise AdapterError("adapter_config.json is not a JSON object")
    if depth(config) > MAX_DEPTH:
        raise AdapterError(f"adapter_config.json nests more than {MAX_DEPTH} levels deep")
    return config


def package_hash(weights_sha256: str, config: dict) -> str:
    """One hash for the weights and the config together: lora_alpha scales the weights, so the same
    weights with another config are another submission."""
    try:
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    except (ValueError, RecursionError):  # nesting that parses but is too deep for the encoder
        raise AdapterError("adapter_config.json cannot be read back: nested too deeply") from None
    return hashlib.sha256(f"{weights_sha256}:{hashlib.sha256(canonical).hexdigest()}".encode()).hexdigest()


def reject_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def unique_keys(pairs: list) -> dict:
    """An object's pairs as a dict, refusing a repeated key as the safetensors loader does."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a key is repeated")
    return found


def safetensors_header(path: Path) -> dict:
    """The tensor table of a safetensors file: name -> {dtype, shape, data_offsets}, all validated."""
    size = Path(path).stat().st_size
    with Path(path).open("rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            raise AdapterError(f"{path.name}: not a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if not 2 <= length <= min(MAX_HEADER_BYTES, size - 8):
            raise AdapterError(f"{path.name}: header length {length} is not plausible")
        raw = f.read(length)
    if not raw.startswith(b"{"):
        raise AdapterError(f"{path.name}: the header is not a JSON object")
    # As strict as the safetensors loader: UTF-8 only, no NaN or Infinity, no lone surrogates.
    try:
        header = json.loads(raw.decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=unique_keys)
        json.dumps(header, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise AdapterError(f"{path.name}: unreadable header: {short(str(exc), 200)}") from None
    if not isinstance(header, dict):
        raise AdapterError(f"{path.name}: the header is not a table of tensors")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise AdapterError(f"{path.name}: __metadata__ must map names to strings")
    if len(header) > MAX_TENSORS:
        raise AdapterError(f"{path.name}: {len(header)} tensors; at most {MAX_TENSORS} are allowed")
    spans = []
    for name, info in header.items():
        ok = (isinstance(info, dict) and set(info) == {"dtype", "shape", "data_offsets"}
              and isinstance(info.get("dtype"), str) and info["dtype"] in DTYPE_BYTES
              and isinstance(info.get("shape"), list) and len(info["shape"]) == 2 and all(map(is_count, info["shape"]))
              and isinstance(info.get("data_offsets"), list) and len(info["data_offsets"]) == 2
              and all(map(is_count, info["data_offsets"])))
        if not ok:
            raise AdapterError(f"{path.name}: tensor {short(name)} is not a 2-D F16, BF16 or F32 tensor with integer "
                               "offsets and nothing else")
        start, end = info["data_offsets"]
        if end - start != info["shape"][0] * info["shape"][1] * DTYPE_BYTES[info["dtype"]]:
            raise AdapterError(f"{path.name}: tensor {short(name)} has the wrong size")
        spans.append((start, end))
    # Like the safetensors loader, require the tensors to fill the data region exactly: no gaps, no overlaps.
    position = 0
    for start, end in sorted(spans):
        if start != position:
            raise AdapterError(f"{path.name}: the tensor data has gaps or overlaps")
        position = end
    if position != size - 8 - length:
        raise AdapterError(f"{path.name}: the tensors do not fill the file")
    return header


def not_finite(path: Path, header: dict) -> list:
    """The tensors of a weights file whose header was checked (safetensors_header) that hold an infinite or NaN
    value. Read without numpy: each exponent byte of every value is mapped to 0 or 1, and a value is not finite when
    all of its own map to 1."""
    found = []
    with Path(path).open("rb") as f:
        base = 8 + struct.unpack("<Q", f.read(8))[0]
        for name, info in header.items():
            start, end = info["data_offsets"]
            f.seek(base + start)
            data, width, hits = f.read(end - start), DTYPE_BYTES[info["dtype"]], -1
            for index, table in EXPONENT_BYTES[info["dtype"]]:
                hits &= int.from_bytes(data[index::width].translate(table), "little")
            if hits:
                found.append(name)
    return found


def max_weights_bytes(contract) -> int:
    """The largest adapter_model.safetensors that can pass check(): every allowed module of every layer at the
    contract's highest rank in F32, plus the largest header. Validators refuse anything larger before downloading
    it, whatever contract.max_adapter_bytes says, so a miner cannot fill a validator's disk with padding."""
    pairs = sum(in_features + out_features for in_features, out_features in contract.module_shapes.values())
    return min(contract.max_adapter_bytes,
               contract.num_layers * contract.max_lora_rank * pairs * max(DTYPE_BYTES.values()) + 8 + MAX_HEADER_BYTES)


def engine_config(config: dict, header: dict) -> dict:
    """The adapter_config.json the inference engine is given, written by the validator from a checked package.

    Only the fields that decide what the adapter computes are kept: its rank, its scaling (lora_alpha, and
    use_rslora, which divides by the square root of the rank instead of the rank) and the modules it adapts,
    taken from the tensors themselves. Whatever else a miner puts in its config, including fields a later
    engine release may start to read, never reaches the engine."""
    modules = sorted({TENSOR.fullmatch(name)["module"].rsplit(".", 1)[-1] for name in header})
    return {"peft_type": "LORA", "r": config["r"], "lora_alpha": config["lora_alpha"],
            "use_rslora": bool(config.get("use_rslora", False)), "bias": "none", "target_modules": modules}


def write_engine_folder(adapter_dir: Path, dest: Path) -> Path:
    """A folder holding exactly what the engine may read of a checked package: its weights, linked or copied, and
    engine_config(). With no other file in it the engine cannot fall back to a pickled adapter_model.bin."""
    adapter_dir, dest = Path(adapter_dir), Path(dest)
    weights = adapter_dir / REQUIRED[1]
    config = engine_config(parse_config((adapter_dir / REQUIRED[0]).read_bytes()), safetensors_header(weights))
    dest.mkdir(parents=True, exist_ok=False)
    try:
        (dest / REQUIRED[1]).symlink_to(weights.resolve())
    except OSError:  # a file system without symbolic links
        shutil.copyfile(weights, dest / REQUIRED[1])
    (dest / REQUIRED[0]).write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    return dest


def check(adapter_dir: Path, contract: Contract) -> dict:
    """Validate a package against the contract; returns a summary or raises AdapterError.

    The summary's "package" hash covers both files (see package_hash).
    """
    adapter_dir = Path(adapter_dir)
    problems = []
    present = {p.name for p in adapter_dir.iterdir() if p.is_file()} if adapter_dir.is_dir() else set()
    problems += [f"missing {name}" for name in REQUIRED if name not in present]
    problems += [f"unexpected file {short(name)}" for name in sorted(present - set(REQUIRED) - set(OPTIONAL))]
    if problems:
        raise AdapterError("; ".join(problems[:20]))

    weights = adapter_dir / "adapter_model.safetensors"
    size = weights.stat().st_size
    if size > max_weights_bytes(contract):
        raise AdapterError(f"adapter_model.safetensors is {size} bytes; the limit is {max_weights_bytes(contract)}")
    config_path = adapter_dir / "adapter_config.json"
    if config_path.stat().st_size > MAX_CONFIG_BYTES:
        raise AdapterError(f"adapter_config.json is larger than {MAX_CONFIG_BYTES} bytes")
    config = parse_config(config_path.read_bytes())

    if config.get("peft_type") != "LORA":
        problems.append(f"peft_type is {short(str(config.get('peft_type')), 50)!r}, expected 'LORA'")
    rank = config.get("r")
    if type(rank) is not int or not 1 <= rank <= contract.max_lora_rank:
        problems.append(f"r must be an integer from 1 to {contract.max_lora_rank}")
    alpha = config.get("lora_alpha")
    if type(alpha) not in (int, float) or not 0 < alpha <= MAX_ALPHA:  # also false for NaN, without float overflow
        problems.append(f"lora_alpha must be a number above 0 and at most {MAX_ALPHA:,}")
    if not config.get("target_modules"):
        problems.append("target_modules is missing")
    problems += [f"{key} is not supported" for key in UNSUPPORTED if config.get(key)]
    if config.get("bias", "none") != "none":
        problems.append("bias must be 'none'")
    if not isinstance(config.get("use_rslora", False), bool):  # a string "false" would switch it on in the engine
        problems.append("use_rslora must be true or false")
    init = config.get("init_lora_weights", True)
    if not (isinstance(init, bool) or (isinstance(init, str) and init.lower() in VLLM_INITS)):
        problems.append(f"init_lora_weights must be true, false or one of {sorted(VLLM_INITS)}")

    try:
        header = safetensors_header(weights)
    except AdapterError as exc:
        raise AdapterError("; ".join(problems[:19] + [str(exc)])) from None
    parts = defaultdict(dict)
    module_pattern = re.compile(contract.lora_module_pattern)
    for name, info in header.items():
        match = TENSOR.fullmatch(name)
        layer = LAYER.fullmatch(match["module"]) if match else None
        if not match:
            problems.append(f"tensor {short(name)} is not a LoRA A/B weight")
        elif not module_pattern.fullmatch(match["module"]) or not layer or layer["name"] not in contract.module_shapes:
            problems.append(f"module {short(match['module'])} may not be adapted (only language-model linear layers)")
        elif int(layer["index"]) >= contract.num_layers:
            problems.append(f"module {short(match['module'])} is past the base model's {contract.num_layers} layers")
        else:
            parts[match["module"]][match["part"]] = (info["shape"], contract.module_shapes[layer["name"]])
    for module, found in sorted(parts.items()):
        if set(found) != {"A", "B"}:
            problems.append(f"module {short(module)} lacks its lora_{'B' if 'A' in found else 'A'} weight")
            continue
        (a, (in_features, out_features)), (b, _) = found["A"], found["B"]
        if a[0] != rank or b[1] != rank:
            problems.append(f"module {short(module)} has rank {a[0]}/{b[1]}, but r is {rank}")
        elif a[1] != in_features or b[0] != out_features:
            problems.append(f"module {short(module)} has lora_A {a} and lora_B {b}; the base model needs "
                            f"[{rank}, {in_features}] and [{out_features}, {rank}]")
    if not parts:
        problems.append("adapter_model.safetensors holds no LoRA weights")
    if not problems:  # a weight that is NaN or infinite spoils every output
        problems += [f"tensor {short(name)} holds a value that is not a finite number"
                     for name in not_finite(weights, header)]
    if problems:
        raise AdapterError("; ".join(problems[:20]) + (f" (and {len(problems) - 20} more)" if len(problems) > 20 else ""))

    weights_sha256 = sha256_file(weights)
    return {"sha256": weights_sha256, "package": package_hash(weights_sha256, config), "bytes": size, "rank": rank,
            "modules": len(parts)}
