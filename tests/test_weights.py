"""Tests for turning round scores into weights."""
import pytest

from pecunia.weights import Entry, records, weights


def entry(uid, block, score):
    return Entry(uid, f"hk{block}", block, score)


def test_records_beat_everything_earlier_and_the_base_model():
    kept = records([entry(1, 100, 0.80), entry(2, 200, 0.803), entry(3, 300, 0.81)], base_score=0.5, margin=0.005)
    assert [e.uid for e, _ in kept] == [1, 3]
    assert records([entry(1, 100, 0.503)], base_score=0.5, margin=0.005) == []  # too close to the base model


def test_unpaid_competitors_raise_the_bar():
    leader, copy, nudged = entry(None, 100, 0.80), entry(2, 200, 0.80), entry(3, 300, 0.803)
    assert [e for e, _ in records([leader, copy, nudged], base_score=0.5, margin=0.005)] == [leader]
    assert weights([leader, copy, nudged], base_score=0.5, margin=0.005) == {}  # the only record is paid to no one


def test_weights_follow_each_records_improvement():
    assert weights([entry(1, 100, 0.8), entry(2, 110, 0.9)], 0.6, 0.0) == pytest.approx({1: 2 / 3, 2: 1 / 3})
    assert weights([entry(1, 100, 0.7)], 0.75, 0.0) == {}


def test_a_staircase_of_hotkeys_earns_no_more_than_its_best_model():
    honest = weights([entry(1, 100, 0.80), entry(9, 200, 0.90)], 0.6, 0.005)
    # The owner of uid 9 also commits weaker versions of the same model from eight more hotkeys.
    steps = [Entry(10 + i, f"step{i}", 150 + i, 0.81 + 0.01 * i) for i in range(8)]
    staircase = weights([entry(1, 100, 0.80), *steps, entry(9, 200, 0.90)], 0.6, 0.005)
    assert staircase[1] == pytest.approx(honest[1])
    assert sum(w for uid, w in staircase.items() if uid != 1) == pytest.approx(honest[9])
