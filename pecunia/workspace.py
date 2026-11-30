"""Where this repo finds pecunia-datasets.

The repos sit side by side in one workspace folder:

  <workspace>/pecunia-subnet/     this repo
  <workspace>/pecunia-datasets/   invoice-v1 schema and qc.py (or set PECUNIA_DATASETS)

Importing this module puts pecunia-datasets/tools on sys.path, so `import qc` works.
"""
import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
DATASETS_REPO = Path(os.environ.get("PECUNIA_DATASETS", WORKSPACE / "pecunia-datasets"))

if not (DATASETS_REPO / "tools" / "qc.py").is_file():
    sys.exit(f"pecunia-datasets not found at {DATASETS_REPO}: check it out next to this repo or set PECUNIA_DATASETS")
sys.path.insert(0, str(DATASETS_REPO / "tools"))
