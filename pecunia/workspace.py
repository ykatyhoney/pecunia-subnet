"""Where this repo finds pecunia-datasets.

pecunia-datasets is private to the subnet owner: the invoice-v1 schema, qc.py and the pools. The repos sit
side by side in one workspace folder:

  <workspace>/pecunia-subnet/     this repo
  <workspace>/pecunia-datasets/   invoice-v1 schema and qc.py (or set PECUNIA_DATASETS)

Importing this module puts pecunia-datasets/tools on sys.path when the checkout is there, so `import qc`
works. Scoring needs it and calls require(), which stops without it. Miners do not have it: checking,
submitting and loading their own training pools (benchmark.py) work without it.
"""
import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
DATASETS_REPO = Path(os.environ.get("PECUNIA_DATASETS", WORKSPACE / "pecunia-datasets"))
FOUND = (DATASETS_REPO / "tools" / "qc.py").is_file()

if FOUND:
    sys.path.insert(0, str(DATASETS_REPO / "tools"))


def require() -> None:
    """Stop unless pecunia-datasets is there: scoring is defined by its schema and qc.py."""
    if not FOUND:
        sys.exit(f"pecunia-datasets not found at {DATASETS_REPO}: scoring needs its schema and qc.py, which only "
                 "the subnet owner's validator has (check it out next to this repo or set PECUNIA_DATASETS)")
