"""Stand-in for pecunia-datasets/tools/qc.py, for running this repo's tests without that repo.

It was rebuilt from what the subnet code calls (validator, schema_errors, financial_checks, load_json,
MINOR_UNIT_EXPONENT, SCHEMA_DIR) and from docs/scoring-specification.md. The real qc.py defines the
checks and tolerances that count; where the two differ, the real one is right. tests/conftest.py
uses this copy only when no real checkout is found.
"""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import jsonschema

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schema"

# ISO 4217 currencies whose minor unit is not 1/100.
MINOR_UNIT_EXPONENT = {"BHD": 3, "IQD": 3, "JOD": 3, "KWD": 3, "LYD": 3, "OMR": 3, "TND": 3,
                       "CLP": 0, "ISK": 0, "JPY": 0, "KRW": 0, "PYG": 0, "UGX": 0, "VND": 0, "XAF": 0, "XOF": 0}

LINE_KEYS = ("quantity", "unit_price", "net_amount", "tax_rate", "tax_amount", "total")
TAX_KEYS = ("rate", "taxable_amount", "tax_amount")


def load_json(path) -> dict:
    """A JSON file with every fractional number as a Decimal, so amounts stay exact."""
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_float=Decimal)


def validator(name: str):
    schema = json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def schema_errors(checker, instance) -> list[str]:
    """One line per way the instance breaks the schema; empty when it is valid."""
    errors = sorted(checker.iter_errors(instance), key=lambda e: [str(p) for p in e.absolute_path])
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}" for e in errors]


def financial_checks(doc: dict) -> list[tuple[str, bool, str]]:
    """(check, passed, detail) for every arithmetic check whose inputs the document prints.

    A check runs only when all its inputs are present, so a document that prints less is checked less.
    Per-line checks return one result per line. A computed value may differ from the printed one by one
    minor unit of the currency per rounded term.
    """
    unit = Decimal(1).scaleb(-MINOR_UNIT_EXPONENT.get(doc.get("currency") or "", 2))
    results: list[tuple[str, bool, str]] = []

    def close(name: str, computed: Decimal, printed: Decimal, terms: int = 1) -> None:
        passed = abs(Decimal(computed) - Decimal(printed)) <= unit * max(terms, 1)
        results.append((name, passed, f"computed {computed}, printed {printed}"))

    def has(entry: dict, *keys: str) -> bool:
        return all(entry.get(key) is not None for key in keys)

    gross = doc.get("prices_include_tax") is True
    lines = [line for line in doc.get("line_items") or [] if isinstance(line, dict)]
    for line in lines:
        if gross and has(line, "quantity", "unit_price", "total"):
            close("line_gross", Decimal(line["quantity"]) * Decimal(line["unit_price"]), line["total"])
        if not gross and has(line, "quantity", "unit_price", "net_amount"):
            close("line_net", Decimal(line["quantity"]) * Decimal(line["unit_price"]), line["net_amount"])
        if has(line, "net_amount", "tax_rate", "tax_amount"):
            close("line_tax", Decimal(line["net_amount"]) * Decimal(line["tax_rate"]) / 100, line["tax_amount"])
        if has(line, "net_amount", "tax_amount", "total"):
            close("line_total", Decimal(line["net_amount"]) + Decimal(line["tax_amount"]), line["total"])
    if doc.get("subtotal") is not None and lines and all(has(line, "net_amount") for line in lines):
        close("subtotal", sum(Decimal(line["net_amount"]) for line in lines), doc["subtotal"], len(lines))

    taxes = [tax for tax in doc.get("tax_breakdown") or [] if isinstance(tax, dict)]
    for tax in taxes:
        if has(tax, *TAX_KEYS):
            close("tax_line", Decimal(tax["taxable_amount"]) * Decimal(tax["rate"]) / 100, tax["tax_amount"])
    if doc.get("tax_total") is not None and taxes and all(has(tax, "tax_amount") for tax in taxes):
        close("tax_total", sum(Decimal(tax["tax_amount"]) for tax in taxes), doc["tax_total"], len(taxes))

    def amount(key: str) -> Decimal:
        return Decimal(doc[key]) if doc.get(key) is not None else Decimal(0)

    if doc.get("grand_total") is not None and doc.get("subtotal") is not None:
        expected = amount("subtotal") - amount("discount_total") + amount("shipping_and_fees")
        if not gross:
            expected += amount("tax_total")
        close("grand_total", expected, doc["grand_total"], 2)
    if doc.get("amount_due") is not None and doc.get("grand_total") is not None:
        close("amount_due", amount("grand_total") - amount("amount_paid"), doc["amount_due"])
    if doc.get("invoice_date") and doc.get("due_date"):
        results.append(("dates", doc["due_date"] >= doc["invoice_date"], f"{doc['invoice_date']} to {doc['due_date']}"))
    return results
