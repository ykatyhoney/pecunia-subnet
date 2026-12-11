# Stand-in for pecunia-datasets (tests only)

The subnet code needs the invoice-v1 schema and `qc.py` from the `pecunia-datasets` repo. This folder holds the smallest stand-in that lets the test suite run without a checkout of that repo:

| File | What it is |
| --- | --- |
| `schema/invoice-v1.schema.json` | The invoice-v1 fields as the prompt skeleton (`pecunia/prompt.py`) and `docs/scoring-specification.md` describe them |
| `tools/qc.py` | The functions the subnet calls: `validator`, `schema_errors`, `financial_checks`, `load_json`, `MINOR_UNIT_EXPONENT`, `SCHEMA_DIR` |
| `schema/examples/*.json` | Five small invoices used as test documents |

It exists only so that the tests run. It is not the subnet owner's schema or checks: `financial_checks` holds one placeholder check.

`tests/conftest.py` uses this folder only when no real checkout is found (next to the repo, or in `PECUNIA_DATASETS`). The miner and the validator never use it on their own.
