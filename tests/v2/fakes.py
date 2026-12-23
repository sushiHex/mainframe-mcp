"""Shared fakes for daemon-level tests (a Models registry that never touches a GPU) and injected clocks."""
from datetime import date, timedelta

from v2.conftest import FakeEmbedder, FakeReranker


def fake_models(config: dict, **kw):
    from mainframe.core.models import Models
    kw.setdefault("embedder_factory", lambda cfg: FakeEmbedder())
    kw.setdefault("reranker_factory", lambda cfg: FakeReranker())
    return Models(config, **kw)


def fake_app(cfg, store, tmp_path):
    from mainframe.app import Mainframe
    from mainframe.service.events import EventStore
    return Mainframe(cfg, models=fake_models(cfg), events=EventStore(tmp_path / "ev.db"), store=store)


def fake_daemon(cfg, store, tmp_path):
    from mainframe.service.daemon import Daemon
    return Daemon(cfg, app=fake_app(cfg, store, tmp_path))


class Mono:
    """A monotonic clock, moved by hand."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Clock:
    """The budget's local day, set by hand."""

    def __init__(self, day=date(2026, 12, 17)):
        self.day = day

    def __call__(self):
        return self.day

    def next_day(self):
        self.day += timedelta(days=1)


class FakeObserver:
    instances = []

    def __init__(self):
        self.scheduled, self.started, self.stopped = [], False, False
        self.emitters = []
        FakeObserver.instances.append(self)

    def schedule(self, handler, path, recursive=False):
        self.scheduled.append((handler, path, recursive))

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return self.started and not self.stopped
