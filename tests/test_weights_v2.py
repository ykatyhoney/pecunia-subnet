"""Tests for weights-v2: paired evidence, records, credits, freshness and the payout."""
import dataclasses
import math
import random
from statistics import fmean

import pytest

from pecunia.weights import Entry, Ranked, evidence, freshness, payout, rank
from pecunia.weights import records as records_v1
from tests.helpers import CONTRACT_V2

C = dataclasses.replace(CONTRACT_V2, qualifier_documents=4)
DOCS = [f"d{i:02}" for i in range(20)]


def rnd(**packages) -> dict:
    """One round of history with equal document weights; a score list covers the first documents, in order."""
    return {"weights": {d: 1 / len(DOCS) for d in DOCS},
            "scores": {name: dict(zip(DOCS, found)) for name, found in packages.items()}}


def entry(hotkey: str, block: int, package: str | None = None, uid="auto") -> Ranked:
    package = package or hotkey
    return Ranked(f"{hotkey}|{package}", hotkey, package, block, block if uid == "auto" else uid)


def records(history, *entries, contract=C, standing=frozenset()):
    return {v.entry.hotkey: v for v in rank(list(entries), "baseline", history, contract, standing) if v.record}


def test_evidence_is_paired_on_the_documents_both_ran():
    history = [rnd(a=[1.0] * 4, b=[0.5] * 20), rnd(a=[1.0] * 20)]  # b did not run in the second round
    documents, delta, error, own, other = evidence("a", "b", history)
    assert (documents, delta, own, other) == (4, pytest.approx(0.5), pytest.approx(1.0), pytest.approx(0.5))
    assert error == pytest.approx(0.0)
    assert evidence("a", "missing", history) == (0, None, None, None, None)


def test_evidence_follows_the_document_weights():
    history = [{"weights": {"x": 0.9, "y": 0.1}, "scores": {"a": {"x": 1.0, "y": 0.0}, "b": {"x": 0.0, "y": 1.0}}}]
    documents, delta, _, own, other = evidence("a", "b", history)
    assert (documents, delta, own, other) == (2, pytest.approx(0.8), pytest.approx(0.9), pytest.approx(0.1))


def test_a_clear_gain_is_a_record_after_one_round():
    found = records([rnd(baseline=[0.5] * 20, alice=[0.7] * 20)], entry("alice", 100))
    assert found["alice"].credit == pytest.approx(math.log(0.5 / 0.3)) and found["alice"].front == "baseline"


def test_a_gain_on_one_document_is_not_proof_but_raises_the_bar():
    history = [rnd(baseline=[0.5] * 20, alice=[0.9] + [0.5] * 19, bob=[0.9] + [0.5] * 19)]
    verdicts = rank([entry("alice", 100), entry("bob", 200)], "baseline", history, C)
    assert [v.record for v in verdicts] == [False, False]
    assert verdicts[0].delta > 0 and verdicts[1].front == "alice" and verdicts[1].delta == pytest.approx(0.0)


def test_evidence_adds_up_over_rounds():
    better_on_four = [0.9] * 4 + [0.5] * 16
    one = [rnd(baseline=[0.5] * 20, alice=better_on_four)]
    assert not records(one, entry("alice", 100))             # four documents of twenty: not yet proof
    assert records(one * 2, entry("alice", 100))["alice"].documents == 40   # the same gain seen twice is


def test_too_few_shared_documents_is_no_record():
    history = [rnd(baseline=[0.5] * 20, alice=[0.9] * 3)]
    assert not records(history, entry("alice", 100))
    assert records(history, entry("alice", 100), contract=dataclasses.replace(C, qualifier_documents=3))


def test_a_copy_and_a_weaker_package_are_not_records():
    history = [rnd(baseline=[0.5] * 20, good=[0.8] * 20, weak=[0.7] * 20)]
    found = records(history, entry("alice", 100, "good"), entry("carol", 150, "good"), entry("bob", 200, "weak"))
    assert set(found) == {"alice"}  # carol's copy scores what alice's does; bob is below the front


def test_an_unpaid_record_raises_the_bar_and_is_paid_to_no_one():
    history = [rnd(baseline=[0.5] * 20, good=[0.8] * 20, nudged=[0.8] * 20)]
    verdicts = rank([entry("gone", 100, "good", uid=None), entry("bob", 200, "nudged")], "baseline", history, C)
    assert [v.record for v in verdicts] == [True, False]
    assert payout([(v.entry.uid, v.credit, 0) for v in verdicts if v.record], C) == ({}, 1.0)


def test_a_staircase_earns_what_its_best_model_earns():
    steps = {f"step{i}": [0.6 + 0.1 * (i + 1)] * 20 for i in range(3)}  # 0.7, 0.8, 0.9
    history = [rnd(baseline=[0.6] * 20, **steps)]
    found = records(history, *(entry(name, 100 + i, uid=7) for i, name in enumerate(steps)))
    assert len(found) == 3
    assert sum(v.credit for v in found.values()) == pytest.approx(math.log(0.4 / 0.1))
    alone = records(history, entry("step2", 100))
    assert alone["step2"].credit == pytest.approx(math.log(0.4 / 0.1))


def test_halving_the_error_is_worth_the_same_anywhere():
    low = records([rnd(baseline=[0.8] * 20, a=[0.9] * 20)], entry("a", 1))["a"].credit
    high = records([rnd(baseline=[0.9] * 20, a=[0.95] * 20)], entry("a", 1))["a"].credit
    assert low == pytest.approx(high) == pytest.approx(math.log(2))


def test_a_perfect_score_has_a_finite_credit():
    assert records([rnd(baseline=[0.5] * 20, a=[1.0] * 20)], entry("a", 1))["a"].credit == pytest.approx(math.log(50))


def test_a_standing_record_stays_while_its_gain_is_positive():
    slightly = [rnd(baseline=[0.5] * 20, alice=[0.9] + [0.5] * 19)]
    assert not records(slightly, entry("alice", 100))
    assert records(slightly, entry("alice", 100), standing={"alice|alice"})
    behind = [rnd(baseline=[0.5] * 20, alice=[0.4] * 20)]
    assert not records(behind, entry("alice", 100), standing={"alice|alice"})


def test_a_package_without_scores_is_no_front():
    history = [rnd(baseline=[0.5] * 20, bob=[0.7] * 20)]
    verdicts = rank([entry("alice", 100), entry("bob", 200)], "baseline", history, C)
    assert verdicts[0].delta is None and not verdicts[0].record
    assert verdicts[1].front == "baseline" and verdicts[1].record


def test_the_same_block_is_ordered_by_hotkey():
    history = [rnd(baseline=[0.5] * 20, x=[0.8] * 20, y=[0.8] * 20)]
    found = records(history, entry("zed", 100, "y"), entry("amy", 100, "x"))
    assert set(found) == {"amy"}


def test_freshness_halves_down_to_the_floor():
    assert [freshness(age, C) for age in (0, 14, 28)] == [1.0, 0.5, 0.25]
    assert freshness(33, C) == C.credit_floor == freshness(1000, C)
    assert freshness(-3, C) == 1.0


def test_without_burning_records_share_everything():
    plain = dataclasses.replace(C, burn_unearned=False)
    weights, burned = payout([(1, 0.3, 0), (2, 0.1, 14), (None, 5.0, 0)], plain)
    assert burned == 0.0 and weights == pytest.approx({1: 0.3 / 0.35, 2: 0.05 / 0.35})
    assert payout([(1, 0.001, 500)], plain) == ({1: 1.0}, 0.0)  # one old record still takes it all


def test_with_burning_only_recent_progress_is_paid_in_full():
    weights, burned = payout([(1, 0.3, 0), (2, 0.1, 14)], C)   # 0.35 of credit x freshness: more than 0.25
    assert burned == pytest.approx(0.0) and sum(weights.values()) == pytest.approx(1.0)
    weights, burned = payout([(1, 0.3, 60), (2, 0.1, 60)], C)  # both at the floor: 0.08 of 0.25
    assert burned == pytest.approx(1 - 0.08 / 0.25) and weights == pytest.approx({1: 0.24, 2: 0.08})
    assert payout([(1, 0.1, 0), (1, 0.05, 0)], C)[0] == pytest.approx({1: 0.6})  # one hotkey, two records


def test_no_paid_record_burns_everything():
    assert payout([], C) == ({}, 1.0)
    assert payout([(None, 0.5, 0)], dataclasses.replace(C, burn_unearned=False)) == ({}, 1.0)


def test_equal_skill_variants_rarely_become_records():
    rng, docs = random.Random(5), [f"d{i:03}" for i in range(300)]
    weights = {d: 1 / len(docs) for d in docs}
    skill = {d: rng.uniform(0.3, 1.0) for d in docs}

    def noisy():
        return {d: min(1.0, max(0.0, s + rng.gauss(0, 0.1))) for d, s in skill.items()}
    lucky = lucky_by_margin = 0
    for _ in range(40):  # 40 rounds, each with 25 variants exactly as good as the leader
        scores = {"baseline": {d: 0.2 for d in docs}, "leader": noisy()}
        scores.update({f"v{i}": noisy() for i in range(25)})
        entries = [entry("leader", 1)] + [entry(f"v{i}", 10 + i) for i in range(25)]
        verdicts = rank(entries, "baseline", [{"weights": weights, "scores": scores}], CONTRACT_V2)
        assert verdicts[0].record
        lucky += sum(v.record for v in verdicts[1:])
        # contract-v1's rule on the same scores: beat everything earlier by 0.005 on this round's mean
        means = [Entry(e.uid, e.hotkey, e.block, fmean(scores[e.package].values())) for e in entries]
        lucky_by_margin += len(records_v1(means, 0.2, 0.005)) - 1
    assert lucky <= 5 and lucky_by_margin >= 20  # of 1,000 variants: 1 against 28 with this seed


def test_captures_of_one_invoice_are_one_piece_of_evidence():
    # alice beats the baseline on one invoice only; the exam holds four captures of every invoice
    better = [0.9] * 4 + [0.5] * 16
    plain = [rnd(baseline=[0.5] * 20, alice=better)] * 2
    grouped = [dict(r, groups={d: f"invoice-{i // 4}" for i, d in enumerate(DOCS)}) for r in plain]
    assert evidence("alice", "baseline", plain)[1] == pytest.approx(evidence("alice", "baseline", grouped)[1])
    assert evidence("alice", "baseline", grouped)[2] > 1.5 * evidence("alice", "baseline", plain)[2]
    assert records(plain, entry("alice", 100))            # eight documents, taken as independent, look like proof
    assert not records(grouped, entry("alice", 100))      # two invoices do not
    assert evidence("alice", "baseline", grouped)[0] == 40  # the count of documents is still what both ran
