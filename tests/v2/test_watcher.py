from pathlib import Path
from types import SimpleNamespace

import pytest

from mainframe.service.watcher import Invalidation, Watcher
from v2.fakes import FakeObserver, Mono


def test_invalidation_dedups_paths_and_measures_quiet():
    clk = Mono()
    d = Invalidation(clock=clk)
    assert d.state(clk()) == (0, float("inf"), False)
    d.touch("C:/a.md"); d.touch("C:/a.md"); d.touch("C:/b.md")
    clk.t += 4
    assert d.state(clk()) == (2, 4, False)          # one atomic view, not three reads
    assert d.take_paths() == ("C:/a.md", "C:/b.md")
    assert d.state(clk()) == (0, float("inf"), False)


def test_a_full_scan_subsumes_the_paths_and_is_not_debounced():
    """One statement, one accumulator: a rescan re-enumerates the lanes, so
    every path recorded before it is already covered."""
    clk = Mono()
    d = Invalidation(clock=clk)
    d.touch("C:/a.md")
    d.reconcile("directory_event")
    d.reconcile("directory_event")            # reasons are a set: no unbounded growth
    d.reconcile("root_event")
    assert d.full is True
    assert d.drain() == ("directory_event", "root_event")
    assert d.state(clk()) == (0, float("inf"), False)      # the paths went with it


def test_taking_paths_leaves_a_racing_reconcile_standing():
    """An index job does NOT subsume a full scan. `decide` chose `index`
    because nothing was pending at snapshot time; the watcher thread can record
    a reason in the gap before the drain, and clearing it there would throw
    away a request nobody acted on."""
    d = Invalidation()
    d.touch("C:/a.md")
    d.reconcile("directory_event")            # races in after the snapshot
    assert d.take_paths() == ("C:/a.md",)
    assert d.full is True
    assert d.drain() == ("directory_event",)


def _ev(src, dest="", is_dir=False, kind="created"):
    return SimpleNamespace(event_type=kind, src_path=src, dest_path=dest, is_directory=is_dir)


def test_watcher_schedules_real_handler_filters_and_flags_overflow(tmp_path):
    d = Invalidation()
    w = Watcher([tmp_path], d, is_relevant=lambda p: p.endswith(".md"), observer_factory=FakeObserver)
    w.start()
    obs = FakeObserver.instances[-1]
    handler, path, recursive = obs.scheduled[0]
    assert obs.started and path == str(tmp_path) and recursive is True
    assert hasattr(handler, "dispatch") and hasattr(handler, "on_any_event")     # a real watchdog handler
    handler.on_any_event(_ev(str(tmp_path / "a.md")))
    handler.on_any_event(_ev(str(tmp_path / "a.txt")))
    handler.on_any_event(_ev(str(tmp_path / "old.md"), dest=str(tmp_path / "new.md")))
    assert sorted(Path(p).name for p in d.take_paths()) == ["a.md", "new.md", "old.md"]
    assert d.full is False
    handler.on_any_event(_ev(str(tmp_path / "sub"), is_dir=True))                 # directory event
    assert d.full is True
    d.drain()
    handler.on_any_event(_ev(str(tmp_path)))                                      # event on the root = overflow
    assert d.full is True
    assert w.alive
    w.restart()
    assert obs.stopped and FakeObserver.instances[-1] is not obs and w.alive
    w.stop()
    assert not w.alive


def test_directory_events_are_filtered_by_is_relevant_dir(tmp_path):
    """a directory event anywhere under repos_dir used to flag a rescan, so
    an out-of-scope repo's .git/node_modules churn drove a full rescan every
    tick. The root path itself still flags unconditionally (a root deletion)."""
    d = Invalidation()
    w = Watcher([tmp_path], d, is_relevant=lambda p: p.endswith(".md"),
                observer_factory=FakeObserver, is_relevant_dir=lambda p: "keep" in p)
    w.start()
    handler = FakeObserver.instances[-1].scheduled[0][0]
    handler.on_any_event(_ev(str(tmp_path / "junk" / "objects"), is_dir=True))
    assert d.full is False and d.take_paths() == ()
    handler.on_any_event(_ev(str(tmp_path / "keep" / "docs"), is_dir=True))
    assert d.full is True
    d.drain()
    # a directory MOVED into scope is judged on its destination too
    handler.on_any_event(_ev(str(tmp_path / "junk"), dest=str(tmp_path / "keep2"), is_dir=True))
    assert d.full is True
    d.drain()
    handler.on_any_event(_ev(str(tmp_path), is_dir=True))          # the root itself: always
    assert d.full is True


def _watch(root, **kw):
    """(the Invalidation, the handler) of a started Watcher on a fake observer."""
    d = Invalidation()
    Watcher([root], d, is_relevant=lambda p: p.endswith(".md"), observer_factory=FakeObserver, **kw).start()
    return d, FakeObserver.instances[-1].scheduled[0][0]


def test_a_modified_directory_asks_for_nothing(tmp_path):
    """It says only that a child changed, and the child sends its own event.
    Windows also sends it for a directory that is LISTED after a change, so
    every rescan's own walk asked for the next rescan."""
    d, handler = _watch(tmp_path)
    handler.on_any_event(_ev(str(tmp_path / "docs"), is_dir=True, kind="modified"))
    handler.on_any_event(_ev(str(tmp_path), is_dir=True, kind="modified"))       # inotify: a root's child changed
    assert d.full is False and d.take_paths() == ()
    handler.on_any_event(_ev(str(tmp_path / "docs"), is_dir=True, kind="created"))
    assert d.drain() == ("directory_event",)
    handler.on_any_event(_ev(str(tmp_path / "x"), dest=str(tmp_path / "docs"), is_dir=True, kind="moved"))
    assert d.drain() == ("directory_event",)


def test_reading_a_document_does_not_queue_it(tmp_path):
    """inotify reports reads, and the indexer reads what it is told about: each
    index job queued the next one."""
    d, handler = _watch(tmp_path)
    for kind in ("opened", "closed_no_write"):
        handler.on_any_event(_ev(str(tmp_path / "a.md"), kind=kind))
    assert d.take_paths() == ()
    handler.on_any_event(_ev(str(tmp_path / "a.md"), kind="closed"))             # closed after writing
    assert d.take_paths() == (str(tmp_path / "a.md"),)


@pytest.mark.parametrize("is_dir", [False, True], ids=["windows", "inotify"])
def test_a_directory_that_left_the_tree_is_recorded(tmp_path, is_dir):
    """A directory moved away or recycled is ONE event, with none for anything
    in it, and Windows reports it as a deleted FILE. What matters is not its
    name but whether the index holds documents below it."""
    held = str(tmp_path / "packages")
    d, handler = _watch(tmp_path, is_relevant_dir=lambda p: False, holds_documents=lambda p: p == held)
    handler.on_any_event(_ev(held, kind="deleted", is_dir=is_dir))
    assert d.take_paths() == (held,)
    handler.on_any_event(_ev(held, dest=str(tmp_path / "renamed"), kind="moved", is_dir=is_dir))
    assert d.take_paths() == (held,)
    handler.on_any_event(_ev(str(tmp_path / "build"), kind="deleted", is_dir=is_dir))
    handler.on_any_event(_ev(held, kind="modified", is_dir=is_dir))
    assert d.take_paths() == () and d.full is False


def test_roots_may_be_a_callable_and_are_re_evaluated(tmp_path):
    """watch_roots() only returns directories that exist AT THAT MOMENT, and
    restart() reused the startup list — a repos_dir (or project) created after
    launch was never watched until a process restart."""
    (tmp_path / "one").mkdir()
    roots = [tmp_path / "one"]
    d = Invalidation()
    w = Watcher(lambda: list(roots), d, is_relevant=lambda p: p.endswith(".md"),
                observer_factory=FakeObserver)
    assert [str(r) for r in w.roots] == [str(tmp_path / "one")]
    w.start()
    (tmp_path / "two").mkdir()
    roots.append(tmp_path / "two")
    w.restart()
    assert [str(r) for r in w.roots] == [str(tmp_path / "one"), str(tmp_path / "two")]
    assert [p for _, p, _ in FakeObserver.instances[-1].scheduled] == [str(tmp_path / "one"), str(tmp_path / "two")]
    handler = FakeObserver.instances[-1].scheduled[0][0]
    handler.on_any_event(_ev(str(tmp_path / "two")))               # the NEW root path: overflow signal
    assert d.full is True


def test_relevance_errors_flag_a_rescan_instead_of_raising(tmp_path):
    d = Invalidation()
    w = Watcher([tmp_path], d, is_relevant=lambda p: 1/0, observer_factory=FakeObserver)
    w.start()
    obs = FakeObserver.instances[-1]
    handler = obs.scheduled[0][0]
    # Should not raise; should ask for a reconcile and record no path
    handler.on_any_event(_ev(str(tmp_path / "a.md")))
    assert d.full is True
    assert d.take_paths() == ()


def test_alive_reports_dead_emitters(tmp_path):
    d = Invalidation()
    w = Watcher([tmp_path], d, is_relevant=lambda p: p.endswith(".md"), observer_factory=FakeObserver)
    w.start()
    obs = FakeObserver.instances[-1]
    assert w.alive  # Default: no emitters, so alive is True

    # One dead emitter -> alive is False
    obs.emitters = [SimpleNamespace(is_alive=lambda: True), SimpleNamespace(is_alive=lambda: False)]
    assert w.alive is False

    # Only one emitter (one root), it's alive -> alive is True
    obs.emitters = [SimpleNamespace(is_alive=lambda: True)]
    assert w.alive is True


def test_start_failure_stops_the_partial_observer(tmp_path):
    class FailingObserver(FakeObserver):
        def start(self):
            raise RuntimeError("no handles")

    d = Invalidation()
    w = Watcher([tmp_path], d, is_relevant=lambda p: p.endswith(".md"), observer_factory=FailingObserver)
    with pytest.raises(RuntimeError, match="no handles"):
        w.start()
    obs = FailingObserver.instances[-1]
    assert obs.stopped is True
    assert w.alive is False
