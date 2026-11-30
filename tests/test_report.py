"""Tests for validator reports: their bytes and hash, the commitment, the median of reports, and disputes."""
import json

import pytest

from pecunia import report as reports


def a_report(**changes) -> dict:
    body = reports.build(round_index=7, exam_digest="e" * 64, contract_version="contract-v2", hotkey="val",
                         scores={"p2": {"d2": 0.123456789, "d1": 1}, "p1": {"d1": 0.5}},
                         outcomes={"p1": {"full": True}}, entries={"alice": {"package": "p1", "block": 100}},
                         ledger={"alice|p1": 6}, strikes={}, cooldowns={})
    return body | changes


def test_a_report_always_has_the_same_bytes():
    body = a_report()
    assert body["scores"] == {"p1": {"d1": 0.5}, "p2": {"d1": 1.0, "d2": 0.123457}}  # rounded and ordered
    data = reports.encode(body)
    assert reports.encode(dict(reversed(list(body.items())))) == data
    assert reports.digest(data) == reports.digest(reports.encode(json.loads(data)))


def test_the_commitment_names_the_round_and_the_hash():
    text = reports.commitment(20778, "ab" * 32)
    assert text == f"report:20778:{'ab' * 32}" and len(text) <= 128
    assert reports.parse_commitment(text) == (20778, "ab" * 32)
    for bad in ("report:7:abc", f"report:x:{'ab' * 32}", f"reports:7:{'ab' * 32}", f"report:7:{'AB' * 32}",
                f"alice/adapter@{'1' * 40}:{'2' * 32}", None, 7):
        assert reports.parse_commitment(bad) is None


def test_a_report_of_another_round_or_exam_is_not_used():
    data = reports.encode(a_report())
    assert reports.decode(data, 7, "e" * 64, "val") == {"scores": {"p1": {"d1": 0.5}, "p2": {"d1": 1.0, "d2": 0.123457}},
                                                        "ledger": {"alice|p1": 6}}
    assert reports.decode(data, 8, "e" * 64, "val") is None
    assert reports.decode(data, 7, "f" * 64, "val") is None
    assert reports.decode(reports.encode(a_report(report="report-v0")), 7, "e" * 64, "val") is None
    for junk in (b"", b"not json", b"[]", b'{"report": "report-v1"}', "text"):
        assert reports.decode(junk, 7, "e" * 64, "val") is None


def test_a_report_republished_under_another_hotkey_is_refused():
    data = reports.encode(a_report())
    assert reports.decode(data, 7, "e" * 64, "copier") is None   # the bytes name "val" as their validator


def test_a_ledger_that_cannot_be_right_is_dropped():
    body = a_report(ledger={"a|p": 3, "b|p": 9, "c|p": -1, "d|p": "3", "e|p": True})
    assert reports.decode(reports.encode(body), 7, "e" * 64, "val")["ledger"] == {"a|p": 3}
    assert reports.decode(reports.encode(a_report(ledger=[1, 2])), 7, "e" * 64, "val")["ledger"] == {}


def test_scores_that_are_not_scores_are_dropped():
    body = a_report(scores={"p1": {"d1": 0.5, "d2": 1.5, "d3": -0.1, "d4": "0.5", "d5": True, "d6": None},
                            "p2": "everything", "p3": {"d1": float("nan")}})
    assert reports.decode(json.dumps(body).encode(), 7, "e" * 64, "val")["scores"] == {"p1": {"d1": 0.5}}


def test_the_median_follows_the_stake():
    assert reports.backed([(0.2, 1), (0.9, 1), (0.5, 1)], 3) == 0.5
    assert reports.backed([(0.2, 10), (0.9, 1), (0.5, 1)], 12) == 0.2       # most of the stake says 0.2
    assert reports.backed([(0.2, 1), (0.9, 1)], 2) == 0.2                   # the lower of two equals
    assert reports.backed([(0.5, 1)], 3) is None                            # too little stake behind it
    assert reports.backed([(0.5, 0), (0.7, 2)], 2) == 0.7                   # no stake: not counted


def test_results_are_the_median_per_package_and_document():
    anchor = {"p1": {"d1": 0.50, "d2": 0.80}, "p2": {"d1": 0.10}}
    second = {"p1": {"d1": 0.52, "d2": 0.10, "d3": 0.9}}
    third = {"p1": {"d1": 0.90}}
    results = reports.median([(60.0, anchor), (25.0, second), (15.0, third)])
    assert results == {"p1": {"d1": 0.50, "d2": 0.80}, "p2": {"d1": 0.10}}
    assert reports.median([(10.0, anchor), (25.0, second), (15.0, third)])["p1"]["d1"] == 0.52
    assert reports.median([]) == {}


def test_a_score_counts_only_with_half_of_the_reporting_stake_behind_it():
    anchor = {"weak": {"q1": 0.2}, "front": {"q1": 0.8, "d2": 0.8}}   # it stopped "weak" at the qualifier
    small = {"weak": {"q1": 0.2, "d2": 1.0}}                           # and says "weak" shines on the rest
    assert reports.median([(90.0, anchor), (10.0, small)]) == {"weak": {"q1": 0.2}, "front": {"q1": 0.8, "d2": 0.8}}
    assert reports.median([(50.0, anchor), (50.0, small)])["weak"]["d2"] == 1.0   # half of the stake is enough
    assert reports.median([(0.0, anchor), (0.0, small)])["weak"]["d2"] == 1.0     # no stake: one report, one voice
    assert reports.median([(0.0, anchor), (5.0, small)]) == {"weak": {"q1": 0.2, "d2": 1.0}}


def test_those_who_stayed_silent_do_not_back_a_score():
    silent, high, low = {}, {"p": {"x": 1.0}}, {"p": {"x": 0.2}}
    # 55% of the stake ran the pair, but neither value has half of all the stake on both of its sides
    assert reports.median([(45.0, silent), (30.0, high), (25.0, low)]) == {}
    assert reports.median([(45.0, silent), (30.0, high), (25.0, high)]) == {"p": {"x": 1.0}}  # 55% say the same
    assert reports.backed([(0.2, 25.0), (1.0, 30.0)], 100.0) is None
    assert reports.backed([(0.5, 60.0), (0.9, 40.0)], 100.0) == 0.5
    assert reports.backed([(0.5, 50.0), (0.9, 50.0)], 100.0) == 0.5   # an even split: the lower value
    assert reports.backed([], 10.0) is None


def test_a_record_gets_an_age_only_with_half_of_the_reporting_stake_behind_it():
    silent, old, older = {}, {"alice|p": 3}, {"alice|p": 1, "bob|q": 0}
    assert reports.ages([(90.0, silent), (10.0, old)]) == {}                    # little stake cannot age a record
    assert reports.ages([(10.0, silent), (90.0, old)]) == {"alice|p": 3}
    assert reports.ages([(10.0, silent), (50.0, old), (40.0, older)]) == {"alice|p": 3}   # the median; bob|q unbacked
    assert reports.ages([(0.0, old), (0.0, old), (0.0, silent)]) == {"alice|p": 3}       # no stake: one voice each
    assert reports.ages([]) == {}


def test_a_validator_far_from_the_results_disputes_them():
    weights = {"d1": 0.5, "d2": 0.5}
    own = {"p1": {"d1": 0.50, "d2": 0.50}, "p2": {"d1": 0.9, "d2": 0.9}, "p3": {"d1": 1.0}}
    results = {"p1": {"d1": 0.51, "d2": 0.49}, "p2": {"d1": 0.9, "d2": 0.5}}
    assert reports.disputes(own, results, weights, 0.02) == {"p2": pytest.approx(0.2)}
    assert reports.disputes(own, results, weights, 0.25) == {}


def test_reports_are_published_to_and_fetched_from_a_folder(tmp_path):
    store = reports.LocalReports(tmp_path / "published")
    assert store.fetch(7, "val") is None
    data = reports.encode(a_report())
    assert store.publish(7, "val", data) == tmp_path / "published" / "7" / "val.json"
    assert store.fetch(7, "val") == data and store.fetch(8, "val") is None
    assert store.fetch(7, "../../etc/passwd") is None
    with pytest.raises(ValueError):
        store.publish(7, "../val", data)
