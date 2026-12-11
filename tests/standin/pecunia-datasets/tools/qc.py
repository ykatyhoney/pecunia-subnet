"""Stand-in for pecunia-datasets/tools/qc.py, for running this repo's tests without that repo.

It holds only what the subnet code calls: validator, schema_errors, financial_checks, load_json,
MINOR_UNIT_EXPONENT and SCHEMA_DIR. financial_checks has a single placeholder check, so that the scorer's
tests have something to count; it is not the subnet owner's set of checks. tests/conftest.py uses this
copy only when no real checkout is found.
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
    """(check, passed, detail) for each check whose inputs the document prints. One placeholder: the grand total
    is the subtotal less the discount, plus shipping and fees, plus the tax total unless prices include tax."""
    if doc.get("grand_total") is None or doc.get("subtotal") is None:
        return []
    unit = Decimal(1).scaleb(-MINOR_UNIT_EXPONENT.get(doc.get("currency") or "", 2))

    def amount(key: str) -> Decimal:
        return Decimal(doc[key]) if doc.get(key) is not None else Decimal(0)

    expected = amount("subtotal") - amount("discount_total") + amount("shipping_and_fees")
    if doc.get("prices_include_tax") is not True:
        expected += amount("tax_total")
    printed = Decimal(doc["grand_total"])
    return [("total", abs(expected - printed) <= unit, f"computed {expected}, printed {printed}")]
