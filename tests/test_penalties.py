"""Tests for strikes and cooldowns (contract-v2's penalties)."""
import dataclasses

from pecunia import penalties
from tests.helpers import CONTRACT_V2

C = dataclasses.replace(CONTRACT_V2, strike_rounds=7, strikes_for_cooldown=2, cooldown_rounds=3)


def test_two_strikes_in_the_window_start_a_cooldown():
    strikes, cooldowns = {}, {}
    assert penalties.strike(strikes, cooldowns, "dave", 10, penalties.PACKAGE, C) is None
    assert not penalties.cooling(cooldowns, "dave", 11)
    assert penalties.strike(strikes, cooldowns, "dave", 12, penalties.RUNAWAY, C) == 16
    assert [penalties.cooling(cooldowns, "dave", r) for r in (12, 13, 15, 16)] == [True, True, True, False]
    assert not penalties.cooling(cooldowns, "erin", 13)


def test_a_reason_counts_once_per_round():
    strikes, cooldowns = {}, {}
    for _ in range(3):
        assert penalties.strike(strikes, cooldowns, "dave", 10, penalties.PACKAGE, C) is None
    assert strikes == {"dave": [[10, penalties.PACKAGE]]}
    assert penalties.strike(strikes, cooldowns, "dave", 10, penalties.REJECTED, C) == 14  # another fault, same round


def test_old_strikes_are_forgotten():
    strikes, cooldowns = {}, {}
    penalties.strike(strikes, cooldowns, "dave", 10, penalties.PACKAGE, C)
    assert penalties.strike(strikes, cooldowns, "dave", 17, penalties.PACKAGE, C) is None  # the first left the window
    assert strikes["dave"] == [[17, penalties.PACKAGE]]
    penalties.strike(strikes, cooldowns, "erin", 10, penalties.REJECTED, C)
    cooldowns["erin"] = 12
    penalties.forget(strikes, cooldowns, 20, C)
    assert strikes == {"dave": [[17, penalties.PACKAGE]]} and cooldowns == {}


def test_a_third_strike_extends_the_cooldown():
    strikes, cooldowns = {}, {}
    penalties.strike(strikes, cooldowns, "dave", 10, penalties.PACKAGE, C)
    assert penalties.strike(strikes, cooldowns, "dave", 11, penalties.PACKAGE, C) == 15
    assert penalties.strike(strikes, cooldowns, "dave", 15, penalties.RUNAWAY, C) == 19


def test_cooldowns_can_be_switched_off():
    off = dataclasses.replace(C, cooldown_rounds=0)
    strikes, cooldowns = {}, {}
    for r in (10, 11, 12):
        assert penalties.strike(strikes, cooldowns, "dave", r, penalties.PACKAGE, off) is None
    assert cooldowns == {}


def test_runaway_is_a_share_of_the_documents():
    assert not penalties.runaway(0, 0, C) and not penalties.runaway(32, 320, C)  # exactly a tenth is still allowed
    assert penalties.runaway(33, 320, C) and penalties.runaway(1, 2, C)


def test_every_reason_is_explained():
    assert set(penalties.EXPLAINED) == {penalties.PACKAGE, penalties.REJECTED, penalties.RUNAWAY}
    assert set(penalties.PERMANENT) == {penalties.PACKAGE, penalties.REJECTED}  # running away is struck every round
