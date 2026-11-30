"""Tests for prompt-v1: how pages and their OCR reach the model."""
import json
from decimal import Decimal

import pytest
from PIL import Image

from pecunia import benchmark, prompt
from pecunia.prompt import load_image
from tests.helpers import CONTRACT


def test_the_prompt_carries_the_pages_and_the_ocr(tmp_path):
    page = tmp_path / "p.png"
    Image.new("RGB", (1654, 2339), "white").save(page)
    image = load_image(page, CONTRACT.max_image_pixels)
    assert image.size == (832, 1216) and image.size[0] * image.size[1] <= CONTRACT.max_image_pixels
    ocr = tmp_path / "p.json"
    ocr.write_text(json.dumps({"blocks": [{"label": "text", "bbox": [0, 0, 1, 1], "text": "Rechnung RE-1"}]}))
    doc = benchmark.Document({"document_id": "d1"}, {}, [page], [ocr])
    request = prompt.build(doc, CONTRACT.max_pages)
    assert "## Page 1\nRechnung RE-1" in request.text and request.images == (page,)
    assert '"amount_due":null' in request.system


def test_pages_are_turned_upright(tmp_path):
    path = tmp_path / "page.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, to be shown turned 90 degrees clockwise
    Image.new("RGB", (640, 320), "white").save(path, exif=exif)
    assert load_image(path, 1 << 20).size == (320, 640)


def test_transparency_is_flattened_onto_white(tmp_path):
    for mode, colour in (("RGBA", (0, 0, 0, 0)), ("LA", (0, 0))):
        path = tmp_path / f"{mode}.png"
        Image.new(mode, (64, 64), colour).save(path)
        image = load_image(path, 1 << 20)
        assert image.mode == "RGB" and image.getpixel((5, 5)) == (255, 255, 255)


def test_ground_truth_json_keeps_decimals_and_skeleton_order():
    text = prompt.ground_truth_json({
        "grand_total": Decimal("19.99"),
        "prices_include_tax": False,
        "supplier": {"tax_id": None, "name": "A & B"},
        "invoice_number": "RE/1",
        "schema_version": "invoice-v1",
        "line_items": [{"unit_price": Decimal("19.99"), "quantity": Decimal("1.50"), "description": "Widget"}],
    })
    assert '"grand_total":19.99' in text and "19.989" not in text
    assert '"quantity":1.5' in text and '"prices_include_tax":false' in text
    assert text.index("schema_version") < text.index("invoice_number") < text.index("prices_include_tax")
    assert text.index("prices_include_tax") < text.index("supplier") < text.index("line_items") < text.index("grand_total")
    assert text.index('"name"') < text.index('"tax_id"')
    assert text.index("description") < text.index("quantity") < text.index("unit_price")


def test_a_broken_ocr_file_is_unreadable(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(OSError, match="could not be read"):
        prompt.page_text(path)
    path.write_text(json.dumps({"blocks": [{"text": 1}]}), encoding="utf-8")
    with pytest.raises(OSError, match="could not be read"):
        prompt.page_text(path)


def test_pages_are_never_scaled_up(tmp_path):
    small = tmp_path / "small.png"
    Image.new("RGB", (320, 448), "white").save(small)
    assert load_image(small, 1_048_576).size == (320, 448)  # never scaled up
