"""The distiller's daily budget of model calls.

Every call, a retry included, is reserved before it is launched, and the
reservation is on disk first: a crash after it costs a call never made, never
a call uncounted. The day is the local date at reservation, and the stored day
only moves forward: a clock set back keeps counting against the latest day
seen (flagged as clock skew), so it cannot reopen a spent day. A file that
cannot be read or written stops all calls until someone looks at it.
"""
import json
from datetime import date, datetime
from pathlib import Path

from mainframe.memory.atomic import write_atomic

# One summary is up to two calls (extract, audit) of two attempts each.
MIN_CALLS_PER_DAY = 4
STEP_CALLS = 2          # a step starts only when both of its first attempts are covered


class Budget:
    def __init__(self, path, max_calls_per_day: int, clock=None):
        if type(max_calls_per_day) is not int or max_calls_per_day < MIN_CALLS_PER_DAY:
            raise ValueError(f"max_calls_per_day must be an int >= {MIN_CALLS_PER_DAY}: {max_calls_per_day!r}")
        self.path, self.limit = Path(path), max_calls_per_day
        self.today = clock or (lambda: datetime.now().date())
        self.fault = ""     # "unreadable" or "unwritable" when the last operation failed closed

    def _read(self) -> dict | None:
        """The stored count, {} when there is none yet, None when unreadable."""
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return {}
        except OSError:
            return None
        try:
            obj = json.loads(raw.decode("utf-8"))
            day = date.fromisoformat(obj["date"])
            calls = obj["calls"]
        except (ValueError, TypeError, KeyError, AttributeError):
            return None
        if type(calls) is not int or calls < 0:
            return None
        return {"date": day, "calls": calls}

    def _current(self) -> tuple[dict | None, date]:
        """(the count that applies now, today), or (None, today) when unreadable."""
        stored, today = self._read(), self.today()
        if stored is None:
            self.fault = "unreadable"
            return None, today
        self.fault = ""
        if not stored or today > stored["date"]:
            return {"date": today, "calls": 0}, today
        return stored, today

    def remaining(self) -> int:
        count, _ = self._current()
        return 0 if count is None else max(0, self.limit - count["calls"])

    def can_start(self) -> bool:
        return self.remaining() >= STEP_CALLS

    @property
    def clock_skew(self) -> bool:
        count, today = self._current()
        return count is not None and today < count["date"]

    def reserve(self) -> bool:
        """Count one call, persisted, before it is launched; False means the
        call must not be made."""
        count, today = self._current()
        if count is None or count["calls"] >= self.limit:
            return False
        try:
            write_atomic(self.path, json.dumps({"date": count["date"].isoformat(), "calls": count["calls"] + 1,
                                                "clock_skew": today < count["date"]}))
        except OSError:
            self.fault = "unwritable"
            return False
        return True
