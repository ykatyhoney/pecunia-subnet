"""Tests for evaluating one adapter: the contract's versions and running a pool in chunks."""
import dataclasses

import pytest

from pecunia import benchmark
from pecunia.evaluation import check_versions, evaluate
from pecunia.inference import EchoEngine
from tests.helpers import CONTRACT, make_pool


def test_a_contract_for_another_scorer_or_prompt_is_refused():
    check_versions(CONTRACT)
    for change in ({"scorer_version": "score-v2"}, {"prompt_version": "prompt-v2"}, {"schema_version": "invoice-v2"}):
        with pytest.raises(ValueError, match="needs another release of this code"):
            check_versions(dataclasses.replace(CONTRACT, **change))


def test_a_pool_is_run_in_chunks(tmp_path):
    pool = benchmark.load_pool([make_pool(tmp_path / "pool")])
    runs = []

    class Counting(EchoEngine):
        def run(self, adapter_dir, requests):
            runs.append(len(requests))
            return super().run(adapter_dir, requests)

    engine = Counting(lambda adapter, request: "{}")
    assert len(pool) > 1
    evaluate(engine, None, pool, CONTRACT, chunk=1)
    assert runs == [1] * len(pool)
    runs.clear()
    evaluate(engine, None, pool, CONTRACT)
    assert runs == [len(pool)]
