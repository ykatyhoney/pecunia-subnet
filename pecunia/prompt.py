"""Model input (prompt-v1): page images plus OCR text, and the instruction every miner trains for.

Validators build every benchmark document's input with build(); miners must build their training
examples with the same function, so an adapter sees at evaluation exactly what it was trained on.
Pages are resized by load_image(), not by the model's processor, so training and evaluation see
the same pixels. Changing anything here is a new prompt version.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageOps

PROMPT_VERSION = "prompt-v1"

SKELETON = {
    "schema_version": "invoice-v1", "document_type": None, "invoice_number": None, "invoice_date": None,
    "due_date": None, "currency": None, "purchase_order_number": None, "payment_terms": None,
    "prices_include_tax": None,
    "supplier": {"name": None, "tax_id": None, "address": None, "country": None},
    "customer": {"name": None, "tax_id": None, "address": None, "country": None},
    "line_items": [{"description": None, "quantity": None, "unit": None, "unit_price": None, "net_amount": None,
                    "tax_rate": None, "tax_amount": None, "total": None}],
    "tax_breakdown": [{"tax_type": None, "rate": None, "taxable_amount": None, "tax_amount": None}],
    "subtotal": None, "discount_total": None, "shipping_and_fees": None, "tax_total": None, "grand_total": None,
    "amount_paid": None, "amount_due": None,
}

SYSTEM = (
    "You extract data from invoices and related business documents (credit and debit notes, pro-forma "
    "invoices, receipts, bills). You get the page images and the OCR text of each page. Reply with exactly "
    "one JSON object in this invoice-v1 format and nothing else:\n"
    + json.dumps(SKELETON, separators=(",", ":")) + "\n"
    "Rules: give only what the document prints and use null for anything it does not print; never calculate "
    "missing values. Amounts and quantities are JSON numbers with a decimal point and no thousands separators "
    "or currency symbols, with signs as printed, except discount_total and amount_paid, which are positive. "
    "Rates are percentages (19, not 0.19). Dates are YYYY-MM-DD. currency and country are ISO codes. "
    "document_type is one of invoice, credit_note, debit_note, proforma_invoice, receipt, bill, other. "
    "An address excludes the country. List every line item in document order, and one tax_breakdown entry "
    "per tax type and rate in the tax summary."
)


@dataclass(frozen=True)
class Request:
    document_id: str
    images: tuple[Path, ...]
    system: str
    text: str


def page_text(path: Path) -> str:
    """One page of normalised OCR output (scripts/preprocess_ocr.py) as text, blocks in reading order.

    A file that cannot be parsed raises OSError, the same as one that cannot be opened. Validators treat
    that as a problem with the local benchmark, not as a failure of the adapter being scored.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        lines = []
        for block in data["blocks"]:
            text = block["text"]
            if not isinstance(text, str):
                raise TypeError("block text is not a string")
            if text.strip():
                lines.append(text)
        return "\n".join(lines)
    except OSError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise OSError(f"OCR file could not be read: {exc}") from None


def _json_number(value: Decimal) -> str:
    """A Decimal as a JSON number, without passing through binary float."""
    if not value.is_finite():
        raise ValueError("ground truth has a non-finite amount")
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _json(value, shape) -> str:
    """Compact JSON. Dict keys follow the prompt skeleton, then any extra keys in their own order."""
    if isinstance(value, Decimal):
        return _json_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        raise TypeError("ground truth contains a float; keep amounts as Decimal so the JSON stays exact")
    if isinstance(value, list):
        item_shape = shape[0] if isinstance(shape, list) and shape else None
        return "[" + ",".join(_json(item, item_shape) for item in value) + "]"
    if isinstance(value, dict):
        order = [key for key in shape if key in value] if isinstance(shape, dict) else []
        order += [key for key in value if key not in order]
        parts = []
        for key in order:
            child = shape.get(key) if isinstance(shape, dict) else None
            parts.append(json.dumps(key, ensure_ascii=False) + ":" + _json(value[key], child))
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"ground truth contains {type(value).__name__}, which is not invoice JSON")


def ground_truth_json(gt: dict) -> str:
    """The assistant completion for one invoice: compact JSON in skeleton order, amounts exact.

    Training must use this, not json.dumps(..., default=float). A Decimal such as 19.99 becomes
    19.989999999999998 once it has been a binary float, and the model then learns the wrong amount.
    """
    if not isinstance(gt, dict):
        raise TypeError("ground truth must be a JSON object")
    return _json(gt, SKELETON)


def build(document, max_pages: int) -> Request:
    """The model input for a benchmark.Document: up to max_pages page images, and OCR text of every page."""
    pages = [f"## Page {n}\n{page_text(path)}" for n, path in enumerate(document.ocr, 1)]
    ocr = "\n\n".join(pages) if pages else "(no OCR text available)"
    text = f"OCR text of the document, page by page:\n\n{ocr}\n\nReturn the invoice-v1 JSON for this document."
    return Request(document.id, tuple(document.pages[:max_pages]), SYSTEM, text)


def load_image(path: Path, max_pixels: int) -> Image.Image:
    """A page as the model sees it: upright (EXIF orientation applied), transparency flattened onto white as
    the OCR step does, RGB, scaled down (never up) to at most max_pixels with both sides multiples of 32."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in ("RGBA", "LA", "P", "PA"):
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image.convert("RGBA"))
        image = image.convert("RGB")
    w, h = image.size
    scale = min(1.0, math.sqrt(max_pixels / (w * h)))
    size = (max(32, int(w * scale) // 32 * 32), max(32, int(h * scale) // 32 * 32))
    return image if size == (w, h) else image.resize(size, Image.Resampling.BICUBIC)
