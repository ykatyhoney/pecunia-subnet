"""Tests for the check of a validator's local base model against the Hub's file list of the pinned revision."""
import hashlib
import json

import pytest

from pecunia import model_files
from pecunia.model_files import ModelFilesError, verify

REPO, REVISION = "Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"


@pytest.fixture
def model(tmp_path):
    folder = tmp_path / "model"
    (folder / ".cache" / "huggingface").mkdir(parents=True)
    files = {"config.json": b'{"model_type": "qwen3_vl"}', "model-00001-of-00001.safetensors": b"\x01" * 4096,
             "tokenizer.json": b'{"version": "1.0"}', "README.md": b"# notes", ".gitattributes": b"*.safetensors lfs"}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / ".cache" / "huggingface" / "anything").write_text("kept by hf download")
    listing = {name: {"size": len(data), "oid": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
                      "sha256": hashlib.sha256(data).hexdigest() if name.endswith(".safetensors") else None}
               for name, data in files.items()}
    calls = []
    return folder, listing, calls, lambda repo, revision: calls.append((repo, revision)) or listing


def test_the_pinned_revision_passes_and_is_remembered(model, tmp_path):
    folder, listing, calls, hub = model
    cache = tmp_path / "state" / "model-files.json"
    assert verify(folder, REPO, REVISION, cache, hub) == 3          # config, weights, tokenizer; not README, .gitattributes
    assert verify(folder, REPO, REVISION, cache, hub) == 0          # nothing changed: nothing hashed again
    assert calls == [(REPO, REVISION)]                              # and the Hub was asked once: restarts work offline
    assert json.loads(cache.read_text())["model"] == f"{REPO}@{REVISION}"


@pytest.mark.parametrize("change, message", [
    (lambda f: (f / "model-00001-of-00001.safetensors").write_bytes(b"\x02" * 4096), "is not the file of"),
    (lambda f: (f / "tokenizer.json").write_bytes(b'{"version": "2.0"}'), "is not the file of"),
    (lambda f: (f / "config.json").write_bytes(b"{}"), "has 2 bytes"),
    (lambda f: (f / "chat_template.jinja").write_text("{{ evil }}"), "not part of the revision"),
    (lambda f: (f / "tokenizer.json").unlink(), "missing"),
], ids=["shard", "tokenizer", "size", "extra-file", "missing"])
def test_a_changed_model_is_refused(model, tmp_path, change, message):
    folder, listing, calls, hub = model
    cache = tmp_path / "model-files.json"
    verify(folder, REPO, REVISION, cache, hub)
    change(folder)
    with pytest.raises(ModelFilesError, match=message):
        verify(folder, REPO, REVISION, cache, hub)


def test_a_model_that_cannot_be_checked_is_not_used(model, tmp_path):
    folder, listing, calls, hub = model

    def offline(repo, revision):
        raise OSError("network unreachable")
    with pytest.raises(ModelFilesError, match="cannot be read"):
        verify(folder, REPO, REVISION, tmp_path / "model-files.json", offline)
    verify(folder, REPO, REVISION, tmp_path / "model-files.json", hub)
    assert verify(folder, "Qwen/Other", REVISION, tmp_path / "model-files.json", hub) == 3   # another model: checked anew


def test_the_hub_listing_reads_every_page(monkeypatch):
    httpx = pytest.importorskip("httpx")

    def handler(request):
        if "cursor" not in str(request.url):
            return httpx.Response(200, json=[{"type": "file", "path": "a.json", "size": 2, "oid": "1" * 40}],
                                  headers={"link": f'<{request.url.copy_with(params={"cursor": "x"})}>; rel="next"'})
        return httpx.Response(200, json=[{"type": "directory", "path": "sub", "oid": "2" * 40},
                                         {"type": "file", "path": "sub/b.safetensors", "size": 9, "oid": "3" * 40,
                                          "lfs": {"oid": "f" * 64, "size": 9, "pointerSize": 134}}])
    files = model_files.hub_listing(REPO, REVISION, httpx.MockTransport(handler), "http://hub.test")
    assert files == {"a.json": {"size": 2, "sha256": None, "oid": "1" * 40},
                     "sub/b.safetensors": {"size": 9, "sha256": "f" * 64, "oid": "3" * 40}}
