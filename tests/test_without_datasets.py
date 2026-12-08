"""Miners work without pecunia-datasets, which only the subnet owner has; scoring refuses to run without it.

Each check runs in a fresh interpreter with PECUNIA_DATASETS pointing at a folder that does not exist,
because pecunia.workspace decides at import time.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from helpers import make_pool

from pecunia import benchmark

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PECUNIA_DATASETS": str(tmp_path / "no-pecunia-datasets")}
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


def test_miner_check_runs_without_pecunia_datasets(tmp_path):
    (tmp_path / "adapter").mkdir()
    done = run(tmp_path, "neurons/miner.py", "check", str(tmp_path / "adapter"))
    assert "pecunia-datasets not found" not in done.stderr
    assert "missing adapter_config.json" in done.stdout + done.stderr  # it got as far as checking the package


def test_a_miners_pool_loads_without_pecunia_datasets_as_it_does_with_it(tmp_path):
    manifest = make_pool(tmp_path / "pool")
    code = ("import json, sys; from pecunia import benchmark; "
            "print(json.dumps({d.id: d.gt for d in benchmark.load_pool([sys.argv[1]])}, default=repr))")
    done = run(tmp_path, "-c", code, str(manifest))
    assert done.returncode == 0, done.stderr
    with_qc = {d.id: d.gt for d in benchmark.load_pool([manifest])}
    assert json.loads(done.stdout) == json.loads(json.dumps(with_qc, default=repr))  # amounts are Decimal in both


def test_scoring_and_the_validator_stop_without_pecunia_datasets(tmp_path):
    for args in (["-c", "import pecunia.scoring"], ["neurons/validator.py", "--help"]):
        done = run(tmp_path, *args)
        assert done.returncode != 0
        assert "pecunia-datasets not found" in done.stderr
