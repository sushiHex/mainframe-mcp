"""The distiller's daily call budget: every model call is reserved, and the
reservation persisted, before it is launched; anything unreadable fails closed."""
import json
from datetime import date

import pytest

from mainframe.distill import budget


class Clock:
    def __init__(self, day):
        self.day = day

    def __call__(self):
        return self.day


def make(tmp_path, limit=4, day=date(2026, 12, 17)):
    clock = Clock(day)
    b = budget.Budget(tmp_path / "budget.json", limit, clock=clock)
    if not (tmp_path / "budget.json").exists():
        b.create()                                       # as the worker does at activation
    return b, clock


def saved(tmp_path):
    return json.loads((tmp_path / "budget.json").read_text(encoding="utf-8"))


def test_each_reservation_is_persisted_and_the_limit_holds(tmp_path):
    b, _ = make(tmp_path)
    assert b.remaining() == 4 and b.can_start()
    for used in (1, 2, 3, 4):
        assert b.reserve()
        assert saved(tmp_path)["calls"] == used          # on disk before the call is launched
    assert not b.reserve() and b.remaining() == 0 and b.fault == ""
    assert saved(tmp_path) == {"date": "2026-12-17", "calls": 4, "clock_skew": False}


def test_a_step_starts_only_when_two_calls_remain(tmp_path):
    b, _ = make(tmp_path)
    b.reserve(), b.reserve(), b.reserve()
    assert b.remaining() == 1 and not b.can_start()


def test_a_new_local_day_starts_a_new_count(tmp_path):
    b, clock = make(tmp_path)
    for _ in range(4):
        b.reserve()
    clock.day = date(2026, 12, 18)
    assert b.remaining() == 4 and b.reserve()
    assert saved(tmp_path) == {"date": "2026-12-18", "calls": 1, "clock_skew": False}


def test_a_step_straddling_midnight_counts_each_call_on_its_own_day(tmp_path):
    b, clock = make(tmp_path)
    b.reserve(), b.reserve()
    assert b.can_start() and b.reserve()                 # 23:59: the extract
    clock.day = date(2026, 12, 18)
    assert b.reserve()                                   # 00:01: the audit
    assert saved(tmp_path)["date"] == "2026-12-18" and saved(tmp_path)["calls"] == 1


def test_a_clock_rolled_back_keeps_the_high_water_day_and_its_count(tmp_path):
    b, clock = make(tmp_path)
    for _ in range(4):
        b.reserve()
    clock.day = date(2026, 12, 16)
    assert b.clock_skew and b.remaining() == 0 and not b.reserve()
    assert saved(tmp_path)["date"] == "2026-12-17"
    clock.day = date(2026, 12, 17)
    assert not b.clock_skew and not b.reserve()
    clock.day = date(2026, 12, 18)
    assert b.reserve()


def test_a_rollback_mid_day_is_recorded_and_still_counts(tmp_path):
    b, clock = make(tmp_path)
    b.reserve()
    clock.day = date(2026, 12, 15)
    assert b.reserve()
    assert saved(tmp_path) == {"date": "2026-12-17", "calls": 2, "clock_skew": True}


@pytest.mark.parametrize("content", [b"{not json", b"[]", b'{"date": "yesterday", "calls": 1}',
                                     b'{"date": "2026-12-17", "calls": -1}', b'{"date": "2026-12-17", "calls": true}',
                                     b"\xff\xfe"])
def test_an_unreadable_budget_fails_closed_and_is_kept(tmp_path, content):
    (tmp_path / "budget.json").write_bytes(content)
    b, clock = make(tmp_path)
    clock.day = date(2027, 1, 1)                         # not even a new day reopens it
    assert not b.reserve() and b.remaining() == 0 and not b.can_start()
    assert b.fault == "unreadable"
    assert (tmp_path / "budget.json").read_bytes() == content


def test_a_reservation_that_cannot_be_saved_is_refused(tmp_path, monkeypatch):
    b, _ = make(tmp_path)

    def full(*a, **kw):
        raise OSError(28, "no space")
    monkeypatch.setattr(budget, "write_atomic", full)
    assert not b.reserve() and b.fault == "unwritable"


def test_a_budget_deleted_after_creation_fails_closed(tmp_path):
    """A missing file is not a first use: deleting it must not grant a new day."""
    b, _ = make(tmp_path)
    for _ in range(4):
        b.reserve()
    (tmp_path / "budget.json").unlink()
    assert not b.reserve() and b.remaining() == 0 and b.fault == "missing"
    assert not (tmp_path / "budget.json").exists()


def test_create_writes_a_zero_count_only_where_there_is_none(tmp_path):
    b = budget.Budget(tmp_path / "budget.json", 4, clock=Clock(date(2026, 12, 17)))
    assert b.remaining() == 0 and b.fault == "missing"
    assert b.create() is True and b.remaining() == 4 and b.fault == ""
    b.reserve()
    assert b.create() is False and saved(tmp_path)["calls"] == 1


def test_a_write_fault_stays_until_a_reservation_is_saved(tmp_path, monkeypatch):
    b, _ = make(tmp_path)
    real = budget.write_atomic

    def full(*a, **kw):
        raise OSError(28, "no space")
    monkeypatch.setattr(budget, "write_atomic", full)
    assert not b.reserve() and b.fault == "unwritable"
    assert b.remaining() == 4 and b.fault == "unwritable"          # a read does not clear it
    monkeypatch.setattr(budget, "write_atomic", real)
    assert b.reserve() and b.fault == ""


@pytest.mark.parametrize("limit", [3, 0, -1, True, 4.0, "60"])
def test_the_limit_is_an_int_of_at_least_four(tmp_path, limit):
    """One summary is up to two calls of two attempts each."""
    with pytest.raises(ValueError):
        budget.Budget(tmp_path / "budget.json", limit)


def test_each_reservation_is_named_by_its_day_and_number(tmp_path):
    b, clock = make(tmp_path)
    assert [b.reserve() for _ in range(2)] == ["2026-12-17#1", "2026-12-17#2"]
    clock.day = date(2026, 12, 18)
    assert b.reserve() == "2026-12-18#1" and b.stored() == (date(2026, 12, 18), 1)
