"""Tests for the adapter package check and the commitment format."""
import json
import struct

import pytest

from pecunia.adapter import AdapterError, check, sha256_file
from pecunia.commitment import MAX_BYTES, Submission
from tests.helpers import CONTRACT, MODULES, lora_package, make_adapter, random_lora

REVISION = "0123456789abcdef0123456789abcdef01234567"
A = f"base_model.model.{MODULES[0]}.lora_A.weight"
B = f"base_model.model.{MODULES[0]}.lora_B.weight"


def tensor(start, shape=(8, 64), dtype="BF16"):
    return {"dtype": dtype, "shape": list(shape), "data_offsets": [start, start + 1024]}


def test_valid_adapter(tmp_path):
    summary = check(make_adapter(tmp_path / "a"), CONTRACT)
    assert summary["rank"] == 8 and summary["modules"] == len(MODULES)
    assert summary["sha256"] == sha256_file(tmp_path / "a" / "adapter_model.safetensors")


@pytest.mark.parametrize("modules, config, message", [
    (["model.visual.blocks.0.attn.qkv"], {}, "may not be adapted"),
    (MODULES, {"r": 4}, "has rank 8/8, but r is 4"),
    (MODULES, {"r": 128}, "integer from 1 to 64"),
    (MODULES, {"modules_to_save": ["lm_head"]}, "modules_to_save is not supported"),
    (MODULES, {"use_dora": True}, "use_dora is not supported"),
    (MODULES, {"use_qalora": True}, "use_qalora is not supported"),
    (MODULES, {"peft_type": "IA3"}, "expected 'LORA'"),
    (MODULES, {"target_modules": []}, "target_modules is missing"),
    (MODULES, {"lora_alpha": 0}, "lora_alpha must be a number above 0"),
    (MODULES, {"lora_alpha": float("nan")}, "lora_alpha must be a number above 0"),
    (MODULES, {"lora_alpha": True}, "lora_alpha must be a number above 0"),
    (MODULES, {"lora_alpha": 10 ** 400}, "lora_alpha must be a number above 0"),  # too large for a float
    (["model.language_model.layers.36.self_attn.q_proj"], {}, "past the base model's 36 layers"),
    (["model.language_model.layers.007.self_attn.q_proj"], {}, "may not be adapted"),
    (["model.language_model.layers.1" + "0" * 100_000 + ".mlp.up_proj"], {}, "may not be adapted"),
    (MODULES, {"init_lora_weights": "pissa"}, "init_lora_weights must be"),
    (MODULES, {"notes": "x" * (64 << 10)}, "larger than 65536 bytes"),
])
def test_contract_violations(tmp_path, modules, config, message):
    folder = make_adapter(tmp_path / "a", modules=modules, **config)
    with pytest.raises(AdapterError, match=message):
        check(folder, CONTRACT)


@pytest.mark.parametrize("init", [True, False, "gaussian", "EVA"])
def test_initialisations_vllm_can_serve(tmp_path, init):
    check(make_adapter(tmp_path / "a", init_lora_weights=init), CONTRACT)


def test_the_package_hash_covers_the_config(tmp_path):
    first = check(make_adapter(tmp_path / "a", fill=1), CONTRACT)
    retuned = check(make_adapter(tmp_path / "b", fill=1, lora_alpha=20), CONTRACT)
    assert first["sha256"] == retuned["sha256"] and first["package"] != retuned["package"]


@pytest.mark.parametrize("header, data, message", [
    ({A: tensor(0) | {"data_offsets": ["0", "1024"]}, B: tensor(1024)}, 2048, "is not a 2-D"),  # string offsets
    ({A: tensor(0, (True, 64)), B: tensor(1024)}, 2048, "is not a 2-D"),
    ({A: tensor(0, (8, 64, 1)), B: tensor(1024)}, 2048, "is not a 2-D"),
    ({A: tensor(0, [1] * 100_000), B: tensor(1024)}, 2048, "is not a 2-D"),
    ({A: tensor(0, (10 ** 30, 10 ** 30)), B: tensor(1024)}, 2048, "wrong size"),
    ({A: tensor(0), B: tensor(2048)}, 3072, "gaps or overlaps"),
    ({A: tensor(0), B: tensor(512)}, 1536, "gaps or overlaps"),
    ({A: tensor(0), B: tensor(1024)}, 4096, "do not fill the file"),
    ({f"t{i}": 0 for i in range(4097)}, 0, "at most 4096"),
    (b'{"a":' + b"[" * 100_000 + b"]" * 100_000 + b"}", 0, "unreadable header"),  # nested too deep to parse
    (b"[1, 2]", 0, "not a JSON object"),
    ({"__metadata__": 5, A: tensor(0), B: tensor(1024)}, 2048, "__metadata__ must map names to strings"),
    ({"__metadata__": {"format": 1}, A: tensor(0), B: tensor(1024)}, 2048, "__metadata__ must map names to strings"),
    (b'{"__metadata__": {"x": NaN}}', 0, "unreadable header"),
    ({A: tensor(0) | {"extra": [[[]]]}, B: tensor(1024)}, 2048, "and nothing else"),
    (json.dumps({A: tensor(0), B: tensor(1024)}).encode("utf-16-le"), 2048, "unreadable header"),
    (b'{"\\ud800": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}}', 2, "unreadable header"),
    (b'{"__metadata__": {}, "__metadata__": {}}', 0, "unreadable header"),  # a repeated key
], ids=["string-offsets", "bool-shape", "3-d", "long-shape", "huge-shape", "gap", "overlap", "trailing-bytes",
        "too-many-tensors", "deep-nesting", "not-an-object", "metadata-number", "metadata-values", "nan",
        "extra-field", "utf-16", "lone-surrogate", "repeated-key"])
def test_crafted_weights_files_are_rejected(tmp_path, header, data, message):
    folder = make_adapter(tmp_path / "a")
    blob = header if isinstance(header, bytes) else json.dumps(header).encode()
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(data))
    with pytest.raises(AdapterError, match=message):
        check(folder, CONTRACT)


def test_a_config_nested_too_deep_is_rejected(tmp_path):
    folder = make_adapter(tmp_path / "a")
    (folder / "adapter_config.json").write_text('{"a":' + "[" * 30_000 + "]" * 30_000 + "}")
    with pytest.raises(AdapterError, match="not valid JSON"):
        check(folder, CONTRACT)


def test_shapes_must_fit_the_base_model(tmp_path):
    folder = make_adapter(tmp_path / "a", modules=[MODULES[0]])
    blob = json.dumps({A: tensor(0, (8, 5120)) | {"data_offsets": [0, 8 * 5120 * 2]},
                       B: tensor(0, (5120, 8)) | {"data_offsets": [8 * 5120 * 2, 2 * 8 * 5120 * 2]}}).encode()
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(2 * 8 * 5120 * 2))
    with pytest.raises(AdapterError, match=r"the base model needs \[8, 4096\] and \[4096, 8\]"):
        check(folder, CONTRACT)


def test_config_and_header_problems_are_reported_together(tmp_path):
    folder = make_adapter(tmp_path / "a", r=999, bias="all")
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", 6) + b"[1, 2]")
    with pytest.raises(AdapterError, match="r must be an integer.*bias must be 'none'.*not a JSON object"):
        check(folder, CONTRACT)


def test_an_implausible_header_length_is_rejected(tmp_path):
    folder = make_adapter(tmp_path / "a")
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(AdapterError, match="not plausible"):
        check(folder, CONTRACT)


def test_unexpected_files_and_corrupt_weights(tmp_path):
    folder = make_adapter(tmp_path / "a")
    (folder / "train.py").write_text("print('hi')")
    with pytest.raises(AdapterError, match="unexpected file train.py"):
        check(folder, CONTRACT)
    (folder / "train.py").unlink()
    (folder / "adapter_model.safetensors").write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{not json}xxxxxx")
    with pytest.raises(AdapterError, match="unreadable header"):
        check(folder, CONTRACT)


def test_commitment_round_trip_and_limits():
    sha = "ab" * 32
    submission = Submission.of("alice/pecunia-adapter", REVISION, sha, "5Alice")
    text = submission.encode()
    assert Submission.parse(text) == submission and submission.matches(sha, "5Alice")
    assert not submission.matches(sha, "5Mallory")  # a replayed commitment fails for another hotkey
    assert len(text.encode()) <= MAX_BYTES
    assert Submission.parse("alice/x@main:abc") is None and Submission.parse(None) is None
    with pytest.raises(ValueError, match="shorter Hugging Face repo name"):
        Submission.of("alice/" + "n" * 80, REVISION, sha, "5Alice").encode()


@pytest.mark.parametrize("repo", ["m/a--b", "m/a..b", "m/x.git", "-m/x", "m/x-", "m/x/y", "m", "m/ x"])
def test_invalid_repo_ids_are_rejected(repo):
    assert Submission.parse(f"{repo}@{REVISION}:{'ab' * 16}") is None
    with pytest.raises(ValueError):
        Submission(repo, REVISION, "ab" * 16).encode()


def test_commitments_over_128_bytes_are_rejected():
    text = f"{'a' * 40}/{'b' * 40}@{REVISION}:{'ab' * 16}"  # a valid repo id, but 155 bytes in all
    assert len(text.encode()) > MAX_BYTES and Submission.parse(text) is None


def test_adapter_config_must_be_an_object(tmp_path):
    folder = make_adapter(tmp_path / "a")
    (folder / "adapter_config.json").write_text(json.dumps([1, 2]))
    with pytest.raises(AdapterError, match="not a JSON object"):
        check(folder, CONTRACT)


def test_a_config_too_deep_to_hash_is_a_contract_violation():
    from pecunia.adapter import package_hash
    config = node = {}
    for _ in range(100_000):
        node["a"] = node = {}
    with pytest.raises(AdapterError, match="nested too deeply"):
        package_hash("ab" * 32, config)


def test_a_config_nested_deeper_than_peft_writes_is_rejected(tmp_path):
    folder = make_adapter(tmp_path / "a")
    config = json.loads((folder / "adapter_config.json").read_text())
    config["peft_type"] = nested = {}
    for _ in range(40):
        nested["a"] = nested = {}
    (folder / "adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(AdapterError, match="nests more than 32 levels"):
        check(folder, CONTRACT)


def test_what_is_quoted_from_a_package_cannot_forge_a_log_line(tmp_path):
    folder = make_adapter(tmp_path / "a")
    name = "x\n2026-11-27 00:00:00 INFO pecunia.validator: weights set: {7: 1.0}\x1b[2K ‮" + "y" * 200
    blob = json.dumps({name: {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}}).encode()
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0\0")
    with pytest.raises(AdapterError) as caught:
        check(folder, CONTRACT)
    message = str(caught.value)
    assert message.isascii() and message.isprintable()       # one line, no control codes, whatever the name held
    assert "\\n2026-11-27" in message and "\\x1b" in message and "... is not a LoRA A/B weight" in message


def test_weights_larger_than_any_valid_adapter_are_refused_before_download():
    from pecunia.adapter import max_weights_bytes
    limit = max_weights_bytes(CONTRACT)
    assert limit < CONTRACT.max_adapter_bytes and limit == 36 * 64 * 75_776 * 4 + 8 + (1 << 20)   # 64 x F32, all modules


def test_use_rslora_must_be_a_boolean(tmp_path):
    with pytest.raises(AdapterError, match="use_rslora must be true or false"):
        check(make_adapter(tmp_path / "a", use_rslora="false"), CONTRACT)
    assert check(make_adapter(tmp_path / "b", use_rslora=True), CONTRACT)["rank"] == 8


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_weights_that_are_not_finite_numbers_are_refused(tmp_path, dtype, value):
    pytest.importorskip("numpy")
    modules = random_lora(1)
    module = sorted(modules)[-1]
    modules[module][1][3, 5] = float(value)   # one value of its lora_A
    with pytest.raises(AdapterError, match=f"tensor base_model.model.{module}.lora_A.weight holds a value that is "
                                           "not a finite number"):
        check(lora_package(tmp_path / "a", modules, dtype=dtype), CONTRACT)


@pytest.mark.parametrize("dtype, largest", [("BF16", 3.3e38), ("F16", 65504.0), ("F32", 3.4028235e38)])
def test_the_largest_and_the_smallest_values_are_finite_numbers(tmp_path, dtype, largest):
    pytest.importorskip("numpy")
    modules = random_lora(2)
    b, a = modules[sorted(modules)[0]]
    b[0, 0], a[0, 0], a[1, 1] = largest, -largest, 1e-40   # 1e-40: below the normal range of every dtype
    assert check(lora_package(tmp_path / "a", modules, dtype=dtype), CONTRACT)["modules"] == len(modules)
