"""Tests for contract-v2's file, its checks and the round clock."""
import dataclasses
import json

import pytest

from pecunia import contract as contracts, rounds
from pecunia.evaluation import check_versions
from tests.helpers import CONTRACT, CONTRACT_V2


def test_the_version_decides_which_contract_a_file_is(tmp_path):
    assert isinstance(CONTRACT, contracts.Contract) and CONTRACT.version == "contract-v1.1"
    assert isinstance(CONTRACT_V2, contracts.ContractV2) and CONTRACT_V2.version == "contract-v2.1"
    data = json.loads(contracts.V2_PATH.read_text(encoding="utf-8"))
    for change in ({"round_blocks": 7200}, {"first_mover_margin": 0.005}):  # contract-v1 fields are not v2 fields
        path = tmp_path / "extra.json"
        path.write_text(json.dumps(data | change), encoding="utf-8")
        with pytest.raises(ValueError, match="unknown fields"):
            contracts.load(path)
    del data["credit_floor"]
    (tmp_path / "less.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        contracts.load(tmp_path / "less.json")


def test_each_contract_has_its_own_scorer():
    check_versions(CONTRACT_V2)
    with pytest.raises(ValueError, match="needs another release of this code"):
        check_versions(dataclasses.replace(CONTRACT_V2, scorer_version="score-v1"))
    with pytest.raises(ValueError, match="needs another release of this code"):
        check_versions(dataclasses.replace(CONTRACT, scorer_version="score-v2"))


@pytest.mark.parametrize("change, problem", [
    ({"deadline_seconds": 0}, "deadline_seconds"),
    ({"report_seconds": 50_000, "settle_seconds": 43_200}, "report_seconds"),
    ({"settle_seconds": 86_400}, "before the next round's deadline"),
    ({"part_weights": {}}, "part_weights"),
    ({"part_weights": {"open": 0}}, "part_weights"),
    ({"baseline": {"repo": "a/b"}}, "baseline"),
    ({"credit_floor": 1.5}, "credit_floor"),
    ({"runaway_share": 0}, "runaway_share"),
    ({"qualifier_documents": 1}, "qualifier_documents"),
])
def test_a_contract_that_cannot_describe_a_round_is_refused(change, problem):
    with pytest.raises(ValueError, match=problem):
        contracts.check_v2(dataclasses.replace(CONTRACT_V2, **change))


def test_a_round_opens_once_a_day_and_closes_ten_minutes_before():
    day = 86_400
    noon = 20_000 * day + 12 * 3600
    rnd = rounds.of(CONTRACT_V2, noon)
    assert rnd.index == 20_000 and rnd.opens == 20_000 * day
    assert rnd.deadline == rnd.opens - 600 and rnd.report == rnd.opens + 41_400 and rnd.settle == rnd.opens + 43_200
    assert rounds.of(CONTRACT_V2, rnd.opens - 1).index == 19_999  # one second earlier it is still the round before
    assert rounds.at(CONTRACT_V2, 20_001).opens == rnd.opens + day
    assert rounds.utc(rnd.opens).endswith("00:00 UTC")


def test_a_commitment_takes_part_in_the_first_round_whose_deadline_it_meets():
    rnd = rounds.of(CONTRACT_V2, 20_000 * 86_400 + 5)
    following = rounds.at(CONTRACT_V2, rnd.index + 1)
    assert rounds.upcoming(CONTRACT_V2, rnd.opens + 5) == following
    assert rounds.upcoming(CONTRACT_V2, following.deadline) == following          # on the deadline still counts
    assert rounds.upcoming(CONTRACT_V2, following.deadline + 1).index == rnd.index + 2  # a second later it waits


def test_an_offset_moves_the_opening_time():
    shifted = dataclasses.replace(CONTRACT_V2, round_offset_seconds=6 * 3600)
    rnd = rounds.of(shifted, 20_000 * 86_400 + 7 * 3600)
    assert rnd.opens == 20_000 * 86_400 + 6 * 3600 and rounds.utc(rnd.opens).endswith("06:00 UTC")
    assert rounds.of(shifted, 20_000 * 86_400 + 5 * 3600).index == rnd.index - 1
