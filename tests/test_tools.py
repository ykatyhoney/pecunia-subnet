"""Tests for the reference trainer's data preparation and the pool owner's OCR script, without their libraries."""
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pecunia import benchmark
from tests.helpers import CONTRACT, make_pool

ROOT = Path(__file__).resolve().parents[1]


def load(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_trainer_does_not_train_on_page_images_cached_for_an_older_pool(tmp_path):
    train = load("training/train_lora.py")
    pool, pages = benchmark.load_pool([make_pool(tmp_path / "pool")]), tmp_path / "adapter-pages"
    first = list(train.rows(pool, CONTRACT, pages))
    assert Image.open(first[0]["images"][0]).getpixel((0, 0)) == (255, 255, 255)
    assert [r["images"] for r in train.rows(pool, CONTRACT, pages)] == [r["images"] for r in first]   # reused
    Image.new("RGB", (640, 960), "black").save(pool[0].pages[0])     # the pool's page is replaced
    again = list(train.rows(pool, CONTRACT, pages))
    with Image.open(again[0]["images"][0]) as page:
        assert page.getpixel((0, 0)) == (0, 0, 0) and page.size == (640, 960)
    assert [r["images"] for r in again[1:]] == [r["images"] for r in first[1:]]      # the others are still reused
    import dataclasses
    smaller = dataclasses.replace(CONTRACT, max_image_pixels=CONTRACT.max_image_pixels // 4)
    assert next(train.rows(pool, smaller, pages))["images"] != again[0]["images"]    # another pixel limit, another copy


def test_the_ocr_script_writes_inside_the_pool_and_a_bad_id_fails_only_its_document(tmp_path, monkeypatch, capsys):
    pytest.importorskip("numpy")
    manifest = make_pool(tmp_path / "pool")
    entries = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    entries[0]["document_id"] = "../outside"                 # would name a file above ocr/
    manifest.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")

    class Pipeline:
        def __init__(self, **options):
            self.options = options

        def predict(self, images, **settings):
            return [SimpleNamespace(json={"res": {"width": image.shape[1], "height": image.shape[0], "parsing_res_list": [
                {"block_label": "text", "block_bbox": [0, 0, 10, 10], "block_content": "Rechnung"}]}}) for image in images]

        def close(self):
            pass
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=Pipeline))
    script = load("scripts/preprocess_ocr.py")
    assert script.main(["--manifest", str(manifest), "--vl-model-dir", "vl", "--layout-model-dir", "layout"]) == 1
    assert "'../outside': failed" in capsys.readouterr().out
    after = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert after[0]["ocr_paths"] == [] and all(e["ocr_paths"] == [f"ocr/{e['document_id']}_p1.json"] for e in after[1:])
    written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.json") if "ocr" in p.parts
                     or p.parent == tmp_path / "pool")
    assert written == sorted(f"pool/ocr/{e['document_id']}_p1.json" for e in after[1:])     # nothing outside ocr/
    page = json.loads((tmp_path / "pool" / after[1]["ocr_paths"][0]).read_text(encoding="utf-8"))
    assert page["engine"] == "PaddleOCR-VL-1.6" and page["blocks"] == [{"label": "text", "bbox": [0, 0, 10, 10],
                                                                         "text": "Rechnung"}]
    done = next(d for d in benchmark.load_pool([manifest]) if d.ocr)   # and the validator's prompt reads what it wrote
    from pecunia import prompt
    assert "## Page 1\nRechnung" in prompt.build(done, CONTRACT.max_pages).text
