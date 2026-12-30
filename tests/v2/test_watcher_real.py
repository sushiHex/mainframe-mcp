"""The tests that drive a REAL watchdog Observer.

Every other watcher test injects a FakeObserver and calls `on_event` by hand —
the right default (real observers are timing-dependent), but it is also why the
live smoke, not the suite, found the directory-event storm, and why a delete
event never reaching the dirty set was invisible. This covers the whole class:
watchdog really dispatches, the handler really runs on its thread, and a
CREATE and a DELETE both land in the dirty set.

Marked `slow` so it can be deselected (`-m "not slow"`); it stays in the
default run and is bounded by a 3 s deadline.
"""
import time
from pathlib import Path

import pytest

from mainframe.service.watcher import Invalidation, Watcher
from v2.helpers import wait_for

DEADLINE_SECONDS = 3.0


@pytest.mark.slow
def test_a_real_observer_delivers_creates_and_deletes(tmp_path):
    seen = Invalidation()
    w = Watcher([tmp_path], seen, is_relevant=lambda p: p.lower().endswith(".md"))
    try:
        w.start()
    except Exception as e:                       # no inotify handles / no FS events here
        pytest.skip(f"cannot start a real observer: {e}")
    try:
        assert w.alive
        f = tmp_path / "a.md"
        f.write_text("# a\n", encoding="utf-8")
        assert wait_for(lambda: any(Path(p).name == "a.md" for p in _peek(seen)), DEADLINE_SECONDS), \
            "the create event never reached the invalidation"
        seen.take_paths()
        f.unlink()
        assert wait_for(lambda: any(Path(p).name == "a.md" for p in _peek(seen)), DEADLINE_SECONDS), \
            "the delete event never reached the invalidation"
    finally:
        w.stop()
    assert not w.alive


@pytest.mark.slow
def test_reading_and_listing_the_tree_asks_for_no_work(tmp_path):
    """What an index job and a rescan do to the tree must not look like a
    change: inotify reports the read, and Windows reports a directory as
    modified when it is listed after a change in it."""
    docs = tmp_path / "docs"
    docs.mkdir()
    doc = docs / "a.md"
    doc.write_text("# a\n", encoding="utf-8")
    seen = Invalidation()
    w = Watcher([tmp_path], seen, is_relevant=lambda p: p.lower().endswith(".md"), is_relevant_dir=lambda p: True)
    try:
        w.start()
    except Exception as e:
        pytest.skip(f"cannot start a real observer: {e}")
    try:
        doc.write_text("# changed\n", encoding="utf-8")
        assert wait_for(lambda: _peek(seen), DEADLINE_SECONDS), "the change never reached the invalidation"
        time.sleep(1.5)                          # everything the write itself reports
        seen.take_paths()
        assert seen.full is False
        for _ in range(3):
            assert [p.read_text(encoding="utf-8") for p in tmp_path.rglob("*.md")] == ["# changed\n"]
            time.sleep(0.5)
        assert _peek(seen) == [] and seen.full is False
    finally:
        w.stop()


def _peek(dirty: Invalidation) -> list:
    """Read the set without draining it (the poll loop runs many times)."""
    with dirty._lock:
        return sorted(dirty._paths)
