"""The distiller in the daemon, shadow mode: take-up by baseline, the
allowlist, round-robin with per-session cooldowns, the terminal statuses, the
budget, and a status snapshot that never carries model text. GPU-free: fake
calls, injected clocks, synthetic transcripts."""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from mainframe.distill import runner, source
from mainframe.memory.lanes import Lanes
from mainframe.service import distiller as dmod
from mainframe.service.distiller import Distiller
from mainframe.service.events import EventStore
from v2.test_distill_session import Clock, Crash, Model, rec, summary

SIDS = [f"0f8e2c1a-1b2c-4d3e-8f40-5a6b7c8d9e{i:02d}" for i in range(10)]
PDIR = None


@pytest.fixture(autouse=True)
def _short_projects_dir(projects_dir, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "PDIR", projects_dir)


class Mono:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def projects_dir():
    """A projects directory under a short root: its subdirectory names spell
    out the long pytest path of the repos, and Windows caps a path at 260."""
    root = Path(tempfile.mkdtemp(prefix="cp"))
    yield root / "p"
    shutil.rmtree(root, ignore_errors=True)


def make(tmp_path, cfg, projects=("alpha",), allow=("alpha",), exclude=(), limit=100, model=None,
         make_projects_dir=True, **kw):
    cfg["distill"].update(mode="shadow", projects=list(allow), max_calls_per_day=limit)
    cfg["paths"]["exclude_projects"] = list(exclude)
    repos = Path(cfg["paths"]["repos_dir"])
    for p in projects:
        (repos / p).mkdir(parents=True, exist_ok=True)
    pdir = PDIR
    if make_projects_dir:
        pdir.mkdir(exist_ok=True)
    env = SimpleNamespace(cfg=cfg, repos=repos, pdir=pdir, events=EventStore(tmp_path / "ev.db"),
                          mono=Mono(), day=Clock(), model=model or Model())
    env.d = distiller(env, **kw)
    return env


def distiller(env, **kw):
    return Distiller(env.cfg, Lanes(env.cfg), env.events, call=env.model, projects_dir=env.pdir,
                     today=env.day, clock=env.mono, **kw)


def write(env, project, sid, texts, pad=0, filler="x"):
    """A transcript of `project` (its cwd recorded first), one summary per text."""
    d = env.pdir / source.encode(env.repos / project)
    d.mkdir(parents=True, exist_ok=True)
    lines = [rec(type="user", cwd=str(env.repos / project), uuid="c0", message={"content": filler * pad})]
    lines += [summary(i, t) for i, t in enumerate(texts, 1)]
    path = d / f"{sid}.jsonl"
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return path


def append(path, *records):
    with open(path, "ab") as f:
        f.write(("\n".join(records) + "\n").encode("utf-8"))


def texts(tag, n=3):
    return [f"- {tag} fact number {i}." for i in range(1, n + 1)]


def meta(env, sid):
    return json.loads((Path(env.cfg["paths"]["mainframe_dir"]) / "distill" / "sessions" / sid / "session.json")
                      .read_text(encoding="utf-8"))


def taken(env):
    root = Path(env.cfg["paths"]["mainframe_dir"]) / "distill" / "sessions"
    return sorted(p.name for p in root.iterdir()) if root.is_dir() else []


def kinds(env, kind):
    return [e["detail"] for e in env.events.recent(200, kind=kind)][::-1]


@pytest.fixture
def reads(monkeypatch):
    """Every transcript path opened for its records or its cwd."""
    seen = []
    checkpoints, cwd_of = source.checkpoints, source.cwd_of

    def spy_checkpoints(path, *a, **kw):
        seen.append(Path(getattr(path, "name", path)).name)       # a path or an open file
        return checkpoints(path, *a, **kw)

    def spy_cwd(path):
        seen.append(Path(getattr(path, "name", path)).name)
        return cwd_of(path)
    monkeypatch.setattr(source, "checkpoints", spy_checkpoints)
    monkeypatch.setattr(source, "cwd_of", spy_cwd)
    return seen


# --- take-up --------------------------------------------------------------

def test_an_old_transcript_is_read_only_once_it_grows_with_a_new_summary(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    old = write(env, "alpha", SIDS[0], texts("old"))
    record_reads = []
    real = source.checkpoints
    monkeypatch.setattr(source, "checkpoints", lambda p, *a, **k: record_reads.append(p) or real(p, *a, **k))

    assert env.d.run_round() is False                     # the baseline: nothing taken up
    base = json.loads((Path(cfg["paths"]["mainframe_dir"]) / "distill" / "baseline.json").read_text("utf-8"))
    assert list(base["projects"]["alpha"].values()) == [old.stat().st_size]
    os.utime(old, (time.time() + 60, time.time() + 60))   # touched, not grown
    env.d.run_round()
    assert record_reads == [] and env.model.attempts == [] and taken(env) == []

    append(old, rec(type="assistant", uuid="a9", message={"content": "more work"}))
    env.d.run_round()                                     # grown, but no new summary
    assert taken(env) == [] and env.model.attempts == []

    append(old, summary(4, "- new fact after the baseline."))
    env.d.run_round()
    assert taken(env) == [SIDS[0]]
    # Read from offset 0: the state is cumulative, so its first step is the first summary.
    assert "old fact number 1" in (Path(meta_dir(env, SIDS[0])) / "summaries" / "summary-001.md").read_text("utf-8")
    assert meta(env, SIDS[0])["steps"] == 1


def meta_dir(env, sid):
    return Path(env.cfg["paths"]["mainframe_dir"]) / "distill" / "sessions" / sid


def test_a_new_transcript_is_taken_up_and_advanced_one_summary_per_round(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[1], texts("new"))
    for n in (1, 2, 3):
        assert env.d.run_round() is True
        assert meta(env, SIDS[1])["steps"] == n
    assert env.d.run_round() is False
    steps = kinds(env, "distill.step")
    assert [s["summary"] for s in steps] == [1, 2, 3] and steps[0]["session"] == SIDS[1]


def test_a_failed_baseline_scan_is_retried_never_taken_as_empty(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg, make_projects_dir=False)
    env.d.run_round()                                     # no projects directory: no baseline at all
    assert env.d.status()["last_error"] == "baseline"
    env.pdir.mkdir()
    old = write(env, "alpha", SIDS[0], texts("old"))
    real = dmod.write_atomic

    def refuse(path, text):
        if Path(path).name == "baseline.json":
            raise OSError("disk full")
        return real(path, text)
    monkeypatch.setattr(dmod, "write_atomic", refuse)
    env.d.run_round()                                     # scanned, but not recorded: still nothing taken
    monkeypatch.setattr(dmod, "write_atomic", real)
    env.d.run_round()
    env.d.run_round()
    assert taken(env) == [] and env.model.attempts == []
    base = json.loads((Path(cfg["paths"]["mainframe_dir"]) / "distill" / "baseline.json").read_text("utf-8"))
    assert list(base["projects"]["alpha"].values()) == [old.stat().st_size]


def test_an_unlistable_project_directory_is_retried_never_an_empty_baseline(tmp_path, cfg, monkeypatch):
    """Path.glob swallows a failed directory scan: an empty baseline would
    make every old transcript look new."""
    env = make(tmp_path, cfg)
    old = write(env, "alpha", SIDS[0], texts("old"))
    locked = os.path.normcase(str(old.parent))
    real = os.scandir

    def scandir(path="."):
        if os.path.normcase(os.fspath(path)) == locked:
            raise PermissionError(13, "access denied", os.fspath(path))
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)
    env.d.run_round()
    assert env.d.status()["last_error"] == "baseline"
    assert not (Path(cfg["paths"]["mainframe_dir"]) / "distill" / "baseline.json").exists() or \
        "alpha" not in json.loads((Path(cfg["paths"]["mainframe_dir"]) / "distill" / "baseline.json")
                                  .read_text("utf-8"))["projects"]
    monkeypatch.setattr(os, "scandir", real)
    env.d.run_round()
    env.d.run_round()
    assert taken(env) == [] and env.model.attempts == []


def test_a_failed_take_up_is_retried_on_the_next_round(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    old = write(env, "alpha", SIDS[0], texts("old"))
    env.d.run_round()
    append(old, summary(4, "- new fact after the baseline."))
    real = dmod.session.create

    def full(*a, **kw):
        raise OSError(28, "no space")
    monkeypatch.setattr(dmod.session, "create", full)
    env.d.run_round()
    assert taken(env) == []
    monkeypatch.setattr(dmod.session, "create", real)
    env.d.run_round()
    assert taken(env) == [SIDS[0]]


def test_only_allowlisted_not_excluded_projects_are_ever_read(tmp_path, cfg, reads):
    env = make(tmp_path, cfg, projects=("alpha", "beta", "gamma"), allow=("alpha", "gamma", "missing"),
               exclude=("gam*",))
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("alpha"))
    write(env, "beta", SIDS[1], texts("beta"))
    write(env, "gamma", SIDS[2], texts("gamma"))
    for _ in range(4):
        env.d.run_round()
    assert set(reads) == {f"{SIDS[0]}.jsonl"}
    assert taken(env) == [SIDS[0]] and meta(env, SIDS[0])["steps"] == 3
    assert env.d.status()["projects"] == ["alpha"]


def test_an_exclusion_holds_whatever_case_the_allowlist_spells(tmp_path, cfg, reads):
    """Windows opens `secretrepo` as `SecretRepo`: the exclusion is applied to
    the project the filesystem resolves the name to, by its case rules."""
    env = make(tmp_path, cfg, projects=("SecretRepo", "alpha"), allow=("secretrepo", "ALPHA", "nothere"),
               exclude=("SecretRepo",))
    env.d.run_round()
    write(env, "SecretRepo", SIDS[0], texts("secret"))
    for _ in range(3):
        env.d.run_round()
    assert SIDS[0] + ".jsonl" not in reads and env.model.attempts == [] and taken(env) == []
    if os.name == "nt":                                   # the enumerated name, never the allowlist's spelling
        assert env.d.status()["projects"] == ["alpha"]
    else:
        assert env.d.status()["projects"] == []


def padded(env, owner, sid, texts_, dir_of="alpha"):
    """A transcript in `dir_of`'s directory whose cwd, recorded past the first
    4 KiB, names `owner`: a swap that keeps the head keeps the identity."""
    d = env.pdir / source.encode(env.repos / dir_of)
    d.mkdir(parents=True, exist_ok=True)
    lines = [rec(type="permission-mode", mode="x" * 5000),
             rec(type="user", cwd=str(env.repos / owner), uuid="c0", message={"content": "hi"})]
    lines += [summary(i, t) for i, t in enumerate(texts_, 1)]
    path = d / f"{sid}.jsonl"
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return path


def test_a_transcript_swapped_after_discovery_is_never_taken_up(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg, projects=("alpha", "beta"))
    env.d.run_round()
    padded(env, "alpha", SIDS[0], texts("AAA"))
    real = source.transcripts

    def then_swap(*a, **kw):
        found = real(*a, **kw)
        padded(env, "beta", SIDS[0], texts("AAA"))        # beta's session under alpha's name, same head
        return found
    monkeypatch.setattr(source, "transcripts", then_swap)
    env.d.run_round()
    assert env.model.attempts == [] and taken(env) == []


def test_a_transcript_swapped_after_take_up_is_blocked_unread(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg, projects=("alpha", "beta"))
    env.d.run_round()
    padded(env, "alpha", SIDS[0], texts("AAA"))
    real = dmod.session.create

    def then_swap(*a, **kw):
        s = real(*a, **kw)
        padded(env, "beta", SIDS[0], texts("AAA"))
        return s
    monkeypatch.setattr(dmod.session, "create", then_swap)
    env.d.run_round()
    assert env.model.attempts == []
    assert (meta(env, SIDS[0])["status"], meta(env, SIDS[0])["steps"]) == ("blocked", 0)


def test_a_session_id_in_two_projects_never_blocks_the_bound_one(tmp_path, cfg):
    """A copy under another project, discovered first, must not decide which
    ledger the id binds to: the existing binding wins, the copy is reported."""
    env = make(tmp_path, cfg, projects=("alpha", "beta"), allow=("alpha", "beta"))
    env.d.run_round()
    write(env, "beta", SIDS[0], texts("BBB"))
    env.d.run_round()
    assert meta(env, SIDS[0])["project"] == "beta"
    write(env, "alpha", SIDS[0], texts("copy"))                 # alpha sorts first
    env.d.run_round()
    env.d.run_round()
    assert (meta(env, SIDS[0])["status"], meta(env, SIDS[0])["steps"]) == ("active", 3)
    copy = env.pdir / source.encode(env.repos / "alpha") / f"{SIDS[0]}.jsonl"
    assert not any("copy fact" in p for p in env.model.prompts)
    assert [e["session"] for e in kinds(env, "distill.ambiguous")] == [SIDS[0]]   # reported once
    assert copy.exists()


def test_an_id_found_twice_before_take_up_is_taken_up_nowhere(tmp_path, cfg):
    env = make(tmp_path, cfg, projects=("alpha", "beta"), allow=("alpha", "beta"))
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "beta", SIDS[0], texts("BBB"))
    env.d.run_round()
    assert taken(env) == [] and env.model.attempts == []
    assert len(kinds(env, "distill.ambiguous")) == 1


def test_the_worker_refuses_a_distill_dir_inside_a_git_checkout(tmp_path, cfg):
    """Session records hold session text, as replay output does."""
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    cfg["paths"]["mainframe_dir"] = str(checkout / "state")
    env = make(tmp_path, cfg)
    write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.start()
    assert env.d.join(timeout=5)
    st = env.d.status()
    assert st["worker_alive"] is False and st["refused"] == "git_checkout"
    assert not (checkout / "state" / "distill").exists() and env.model.attempts == []


def test_a_session_records_the_enumerated_project_name(tmp_path, cfg):
    env = make(tmp_path, cfg, projects=("Alpha",), allow=("Alpha",))
    env.d.run_round()
    write(env, "Alpha", SIDS[0], texts("a", 1))
    env.d.run_round()
    assert meta(env, SIDS[0])["project"] == "Alpha"


# --- rounds and cooldowns -------------------------------------------------

def test_round_robin_one_summary_per_session_per_round_rotating_start(tmp_path, cfg):
    env = make(tmp_path, cfg, limit=4)                    # two steps a day
    env.d.run_round()
    for i in range(3):
        write(env, "alpha", SIDS[i], texts(f"s{i}"))
    per_day = []
    for _ in range(3):
        before = [meta(env, s)["steps"] if s in taken(env) else 0 for s in SIDS[:3]]
        env.d.run_round()
        env.d.run_round()                                 # exhausted: nothing more today
        after = [meta(env, s)["steps"] for s in SIDS[:3]]
        per_day.append([a - b for a, b in zip(after, before)])
        env.day.day = env.day.day.fromordinal(env.day.day.toordinal() + 1)
    assert all(sorted(d) == [0, 1, 1] for d in per_day), per_day
    assert [meta(env, s)["steps"] for s in SIDS[:3]] == [2, 2, 2]


def test_the_rotation_survives_a_restart(tmp_path, cfg):
    """A daemon restarted every day must not serve the same sessions first."""
    env = make(tmp_path, cfg, limit=4)                    # two steps a day
    env.d.run_round()
    for i in range(3):
        write(env, "alpha", SIDS[i], texts(f"s{i}"))
    for _ in range(3):
        env.d = distiller(env)                            # restarted
        env.d.run_round()
        env.d.run_round()
        env.day.day = env.day.day.fromordinal(env.day.day.toordinal() + 1)
    assert [meta(env, s)["steps"] for s in SIDS[:3]] == [2, 2, 2]


def test_one_sessions_unexpected_error_fails_only_that_session(tmp_path, cfg):
    def model(m, prompt, **kw):
        if "AAA" in prompt.rsplit("SUMMARY:", 1)[1]:
            raise RuntimeError("a defect")
        return Model()(m, prompt)
    env = make(tmp_path, cfg, model=model)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB"))
    assert env.d.run_round() is True                      # A raised first; B still advanced
    assert meta(env, SIDS[1])["steps"] == 1 and meta(env, SIDS[0])["steps"] == 0
    assert env.d.wake_in() == pytest.approx(120)          # A cools down on its own streak
    failed = kinds(env, "distill.failed")
    assert [(f["session"], f["category"]) for f in failed] == [(SIDS[0], "internal")]
    assert env.d.status()["last_error"] == "internal"


def test_a_failure_shows_in_the_status_while_the_round_goes_on(tmp_path, cfg):
    seen = []

    def model(m, prompt, **kw):
        if "AAA" in prompt.rsplit("SUMMARY:", 1)[1]:
            return {"ok": False, "text": "", "cost_usd": 0.0, "error": "exit"}
        seen.append(env.d.status()["last_error"])
        return Model()(m, prompt)
    env = make(tmp_path, cfg, model=model)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB"))
    env.d.run_round()
    assert seen and set(seen) == {"call"}


def test_a_worker_that_cannot_start_leaves_nothing_to_join(tmp_path, cfg, monkeypatch):
    class Unstartable(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")
    monkeypatch.setattr(dmod.threading, "Thread", Unstartable)
    env = make(tmp_path, cfg)
    with pytest.raises(RuntimeError):
        env.d.start()
    assert env.d.stop(timeout=0) is True and env.d.status()["worker_alive"] is False


def test_a_wait_never_exceeds_what_threading_accepts(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.interval = 60.0 * 10 ** 9                      # past the config's bound
    assert env.d.wake_in() <= min(threading.TIMEOUT_MAX, dmod.MAX_WAKE_SECONDS)


def test_cooldowns_are_per_session(tmp_path, cfg):
    model = Model(fail=lambda m, p: "exit" if "AAA" in p.rsplit("SUMMARY:", 1)[1] else None)
    env = make(tmp_path, cfg, model=model)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB", 5))
    env.d.run_round()
    assert meta(env, SIDS[1])["steps"] == 1 and meta(env, SIDS[0])["steps"] == 0
    assert env.d.wake_in() == pytest.approx(120)          # one failure: a 120 s cooldown, under the interval
    attempts = len(model.attempts)

    env.mono.t += 60
    env.d.run_round()                                     # A cooling down; B's success does not reset it
    assert meta(env, SIDS[1])["steps"] == 2 and len(model.attempts) == attempts + 2
    env.mono.t += 61
    env.d.run_round()
    assert meta(env, SIDS[1])["steps"] == 3 and len(model.attempts) == attempts + 2 + 2 + 2
    assert env.d.wake_in() == pytest.approx(240)          # a second failure doubles A's cooldown

    model.fail = None
    env.mono.t += 241
    env.d.run_round()
    assert meta(env, SIDS[0])["steps"] == 1
    assert env.d.wake_in() == pytest.approx(30 * 60)
    failed = kinds(env, "distill.failed")
    assert [f["category"] for f in failed] == ["call", "call"] and failed[0]["session"] == SIDS[0]


# --- terminal statuses ----------------------------------------------------

def test_a_session_under_another_pin_is_frozen_and_kept(tmp_path, cfg):
    env = make(tmp_path, cfg, pin=("v0", "0" * 64))
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("pinned"))
    env.d.run_round()
    assert meta(env, SIDS[0])["steps"] == 1
    env.d = distiller(env)                                # the running code differs
    attempts = len(env.model.attempts)
    env.d.run_round()
    env.d.run_round()
    assert meta(env, SIDS[0])["status"] == "frozen" and meta(env, SIDS[0])["steps"] == 1
    assert len(env.model.attempts) == attempts
    assert env.d.status()["sessions"]["frozen"] == 1


def test_consumed_bytes_changed_is_changed_and_another_head_is_blocked(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    a = write(env, "alpha", SIDS[0], texts("AAA"), pad=5000)
    b = write(env, "alpha", SIDS[1], texts("BBB"), pad=5000)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("rewritten"), pad=5000)            # same head, consumed bytes differ
    write(env, "alpha", SIDS[1], texts("BBB"), pad=5000, filler="y")      # another file under the same name
    env.d.run_round()
    assert meta(env, SIDS[0])["status"] == "changed" and meta(env, SIDS[0])["steps"] == 1
    assert meta(env, SIDS[1])["status"] == "blocked" and meta(env, SIDS[1])["reason"] == "transcript identity differs"
    assert [e["session"] for e in kinds(env, "distill.changed")] == [SIDS[0]]
    assert [(e["session"], e["reason"]) for e in kinds(env, "distill.blocked")] == \
        [(SIDS[1], "transcript identity differs")]
    s = env.d.status()["sessions"]
    assert (s["changed"], s["blocked"], s["active"]) == (1, 1, 0)
    assert a.exists() and b.exists()


def test_a_corrupted_record_is_blocked_and_the_others_continue(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB"))
    env.d.run_round()
    (meta_dir(env, SIDS[0]) / "session.json").write_text("{not json", encoding="utf-8")
    env.d = distiller(env)
    env.d.run_round()
    assert meta(env, SIDS[1])["steps"] == 2
    assert (meta_dir(env, SIDS[0]) / "session.json").read_text(encoding="utf-8") == "{not json"
    assert env.d.status()["sessions"]["blocked"] == 1
    assert [e["session"] for e in kinds(env, "distill.blocked")] == [SIDS[0]]


def test_a_corrupt_records_own_values_never_reach_an_event(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.run_round()
    m = meta(env, SIDS[0])
    m.update(schema=99, project="SECRET-PROJECT-TEXT from a damaged file")
    (meta_dir(env, SIDS[0]) / "session.json").write_text(json.dumps(m), encoding="utf-8")
    env.d = distiller(env)
    env.d.run_round()
    events = env.events.recent(200, kind="distill.blocked")
    assert [e["detail"]["session"] for e in events] == [SIDS[0]]
    assert "SECRET" not in json.dumps(events)


def test_a_blocked_records_values_never_break_the_status(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB"))
    env.d.run_round()
    m = meta(env, SIDS[0])
    m.update(steps_on_date="many", steps="x")                    # step_date stays today's
    (meta_dir(env, SIDS[0]) / "session.json").write_text(json.dumps(m), encoding="utf-8")
    env.d = distiller(env)
    env.d.run_round()
    st = env.d.status()
    assert st["sessions"]["blocked"] == 1 and st["steps_today"] == 2 and st["initializing"] is False


# --- budget ---------------------------------------------------------------

def test_budget_exhaustion_suspends_and_resumes_the_next_day(tmp_path, cfg):
    env = make(tmp_path, cfg, limit=4)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.run_round()
    env.d.run_round()
    attempts = len(env.model.attempts)
    for _ in range(3):
        assert env.d.run_round() is False
    assert len(env.model.attempts) == attempts == 4 and meta(env, SIDS[0])["steps"] == 2
    st = env.d.status()
    assert st["budget"]["suspended"] is True and st["calls_today"] == 4 and st["last_error"] == ""
    assert len(kinds(env, "distill.budget")) == 1 and not kinds(env, "distill.failed")
    assert env.d.wake_in() == pytest.approx(30 * 60)

    env.day.day = env.day.day.fromordinal(env.day.day.toordinal() + 1)
    assert env.d.run_round() is True
    assert meta(env, SIDS[0])["steps"] == 3
    st = env.d.status()
    assert st["budget"]["suspended"] is False and st["steps_today"] == 1 and st["calls_today"] == 2


def test_a_spent_budget_still_classifies_every_session(tmp_path, cfg):
    """Frozen, changed and blocked need no call: a spent day must not hide them."""
    env = make(tmp_path, cfg, limit=4, pin=("v0", "0" * 64))
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB"), pad=5000)
    env.d.run_round()                                     # two steps: the day is spent
    write(env, "alpha", SIDS[1], texts("rewritten"), pad=5000)
    env.d.run_round()
    assert meta(env, SIDS[1])["status"] == "changed"
    env.d = distiller(env)                                # the running code differs
    env.d.run_round()
    assert meta(env, SIDS[0])["status"] == "frozen" and len(env.model.attempts) == 4


def test_the_budget_is_created_once_and_its_loss_stops_all_calls(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    budget_file = Path(cfg["paths"]["mainframe_dir"]) / "distill" / "budget.json"
    assert json.loads(budget_file.read_text(encoding="utf-8"))["calls"] == 0
    write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.run_round()
    budget_file.unlink()
    env.d = distiller(env)                                # a restart does not recreate it either
    for _ in range(2):
        env.d.run_round()
    assert len(env.model.attempts) == 2 and not budget_file.exists()
    assert env.d.status()["budget"]["fault"] == "missing" and env.d.status()["last_error"] == "budget"


# --- experiment records ----------------------------------------------------

def utc(text) -> datetime:
    t = datetime.fromisoformat(text)
    assert t.utcoffset() == timedelta(0), text
    return t


def test_sessions_record_take_up_time_and_admission_order_across_restarts(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA", 1))
    write(env, "alpha", SIDS[1], texts("BBB", 1))
    env.d.run_round()
    env.d = distiller(env)
    write(env, "alpha", SIDS[2], texts("CCC", 1))
    env.d.run_round()
    assert sorted(meta(env, s)["admission"] for s in SIDS[:2]) == [1, 2] and meta(env, SIDS[2])["admission"] == 3
    assert utc(meta(env, SIDS[0])["taken_up_at"]) <= utc(meta(env, SIDS[2])["taken_up_at"])
    steps = [json.loads(x) for x in (meta_dir(env, SIDS[0]) / "run-1" / "steps.jsonl").read_text("utf-8")
             .splitlines()]
    assert utc(steps[0]["committed_at"]) >= utc(meta(env, SIDS[0])["taken_up_at"])


def test_every_attempt_is_logged_when_reserved_committed_or_not(tmp_path, cfg):
    model = Model(fail=lambda m, p: "exit" if m == "sonnet" else None)       # every audit fails
    env = make(tmp_path, cfg, model=model)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA", 1))
    env.d.run_round()
    assert meta(env, SIDS[0])["steps"] == 0                                    # nothing committed
    log = [json.loads(x) for x in (Path(cfg["paths"]["mainframe_dir"]) / "distill" / "attempts.jsonl")
           .read_text("utf-8").splitlines()]
    reserved = [x for x in log if "reserved_at" in x]
    assert [(x["pass"], x["model"], x["attempt"]) for x in reserved] == \
        [("extract", "haiku", 1), ("audit", "sonnet", 1), ("audit", "sonnet", 2)]
    assert {x["session"] for x in log} == {SIDS[0]} and {x["summary"] for x in log} == {"u1"}
    assert [x["outcome"] for x in log if "outcome" in x] == ["ok", "exit", "exit"]
    assert len(reserved) == len(model.attempts) == json.loads(
        (Path(cfg["paths"]["mainframe_dir"]) / "distill" / "budget.json").read_text("utf-8"))["calls"]


def test_no_call_is_made_that_the_attempt_log_cannot_record(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA", 1))
    real = dmod.session._append

    def refuse(path, records, *a, **kw):
        if Path(path).name == "attempts.jsonl":
            raise OSError(28, "no space")
        return real(path, records, *a, **kw)
    monkeypatch.setattr(dmod.session, "_append", refuse)
    env.d.run_round()
    assert env.model.attempts == [] and env.d.status()["last_error"] == "io"
    assert env.d.status()["attempts"]["fault"] == "unwritable"


def test_a_change_to_the_runner_or_the_scrubber_freezes_a_session(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.run_round()
    monkeypatch.setattr(runner, "SYSTEM", runner.SYSTEM + " Be brief.")
    env.d = distiller(env)
    env.d.run_round()
    assert meta(env, SIDS[0])["status"] == "frozen" and meta(env, SIDS[0])["steps"] == 1


# --- events and status ----------------------------------------------------

def test_no_model_text_reaches_events_or_status(tmp_path, cfg):
    class Leaky(Model):
        def __call__(self, model, prompt, **kw):
            self.attempts.append(model)
            return {"ok": True, "text": "SECRET-MODEL-TEXT is not json", "cost_usd": 0.0, "error": ""}
    env = make(tmp_path, cfg, model=Leaky())
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.run_round()
    st = env.d.status()
    assert st["last_error"] == "bad_reply"
    assert [e["category"] for e in kinds(env, "distill.failed")] == ["bad_reply"]
    assert "SECRET" not in json.dumps(env.events.recent(200)) and "SECRET" not in json.dumps(st)


def test_a_raising_call_is_reported_by_category_and_the_worker_lives(tmp_path, cfg):
    def boom(model, prompt, **kw):
        raise RuntimeError("SECRET-MODEL-TEXT in an exception")
    env = make(tmp_path, cfg, model=boom)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.start()
    try:
        deadline = time.monotonic() + 10
        while env.d.status()["last_error"] != "internal" and time.monotonic() < deadline:
            time.sleep(0.02)
        st = env.d.status()
        assert st["last_error"] == "internal" and st["worker_alive"] is True
        assert "SECRET" not in json.dumps(env.events.recent(200)) and "SECRET" not in json.dumps(st)
    finally:
        assert env.d.stop(timeout=10)


def test_an_event_failure_never_reruns_a_step(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA", 1))

    def down(*a, **kw):
        raise OSError("events.db locked")
    monkeypatch.setattr(env.events, "emit", down)
    assert env.d.run_round() is True
    assert env.d.run_round() is False
    assert meta(env, SIDS[0])["steps"] == 1 and len(env.model.attempts) == 2


def test_status_is_initializing_until_hydrated_and_a_copy(tmp_path, cfg):
    env = make(tmp_path, cfg)
    st = env.d.status()
    assert st["initializing"] is True and st["worker_alive"] is False and st["mode"] == "shadow"
    env.d.run_round()
    st = env.d.status()
    assert st["initializing"] is False
    st["sessions"]["active"] = -1
    assert env.d.status()["sessions"]["active"] == 0
    assert set(st) >= {"mode", "projects", "initializing", "sessions", "live", "pending", "steps_today",
                       "calls_today", "budget", "clock_skew", "last_pass", "last_error", "worker_alive",
                       "prompt_version"}


def test_status_snapshots_are_consistent_under_concurrent_reads(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    for i in range(3):
        write(env, "alpha", SIDS[i], texts(f"s{i}", 5))
    seen, problems, done = [], [], threading.Event()

    def reader():
        last = -1
        while not done.is_set():
            st = env.d.status()
            if sum(st["sessions"].values()) not in (0, 3) or st["steps_today"] < last:
                problems.append(st)
            last = st["steps_today"]
            st["sessions"].clear()                        # a caller's copy: never the worker's
            seen.append(last)
            time.sleep(0.001)                             # a busy loop would starve the worker of the GIL
    readers = [threading.Thread(target=reader) for _ in range(4)]
    for t in readers:
        t.start()
    env.d.start()
    try:
        deadline = time.monotonic() + 20
        while env.d.status()["steps_today"] < 15 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        done.set()
        for t in readers:
            t.join(10)
        assert env.d.stop(timeout=10)
    assert env.d.status()["steps_today"] == 15 and not problems and seen
    assert env.d.status()["worker_alive"] is False


# --- round 2 ----------------------------------------------------------------

def tagged(tag):
    """A fake call failing with `error` for the summaries that carry `tag`."""
    return lambda error: Model(fail=lambda m, p: error if tag in p.rsplit("SUMMARY:", 1)[1] else None)


def test_an_orphan_stops_every_launch_until_the_daemon_restarts(tmp_path, cfg):
    model = tagged("AAA")("orphan")
    env = make(tmp_path, cfg, model=model)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB"))
    env.d.run_round()
    assert len(model.attempts) == 1                       # B is never launched beside A's child
    env.mono.t += 10 ** 6                                 # past every cooldown
    env.d.run_round()
    assert len(model.attempts) == 1 and meta(env, SIDS[1])["steps"] == 0
    assert env.d.status()["halted"] == "orphan"
    assert [e["session"] for e in kinds(env, "distill.orphan")] == [SIDS[0]]
    model.fail = None
    env.d = distiller(env)                                # a restart lifts it
    env.d.run_round()
    assert meta(env, SIDS[1])["steps"] == 1 and env.d.status()["halted"] == ""


def test_a_take_up_that_raises_skips_that_transcript_only_and_cools_down(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB"))
    real, tried = dmod.session.create, []

    def create(root, sid, *a, **kw):
        if sid == SIDS[0]:
            tried.append(sid)
            raise RecursionError("a record nested too deep")
        return real(root, sid, *a, **kw)
    monkeypatch.setattr(dmod.session, "create", create)
    assert env.d.run_round() is True
    assert meta(env, SIDS[1])["steps"] == 1 and tried == [SIDS[0]]
    env.d.run_round()
    assert tried == [SIDS[0]]                             # cooling down: not read again at once
    env.mono.t += 10 ** 4
    env.d.run_round()
    assert tried == [SIDS[0]] * 2 and env.d.status()["last_error"] == "internal"


def test_a_ledger_that_breaks_hydration_is_blocked_and_the_others_run(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA"))
    write(env, "alpha", SIDS[1], texts("BBB"))
    env.d.run_round()
    real = dmod.session.load

    def load(root, sid, *a, **kw):
        if sid == SIDS[0]:
            raise RecursionError("a ledger nested too deep")
        return real(root, sid, *a, **kw)
    monkeypatch.setattr(dmod.session, "load", load)
    monkeypatch.setattr(dmod.session, "recover", load, raising=False)
    env.d = distiller(env)
    assert env.d.run_round() is True
    assert meta(env, SIDS[1])["steps"] == 2 and meta(env, SIDS[0])["steps"] == 1
    assert env.d.status()["sessions"]["blocked"] == 1


def test_on_a_case_sensitive_filesystem_Repo_and_repo_never_cross(tmp_path, cfg, monkeypatch, reads):
    """Names compare by the filesystem's own rule: case-blind on Windows,
    exact elsewhere, where `Repo` and `repo` are two projects."""
    monkeypatch.setattr(source, "fold", lambda p: source._path(p), raising=False)    # a case-sensitive rule
    env = make(tmp_path, cfg, projects=("Repo",), allow=("Repo",))
    env.d.run_round()
    write(env, "repo", SIDS[0], texts("other project"))
    for _ in range(3):
        env.d.run_round()
    assert taken(env) == [] and env.model.attempts == [] and reads == []
    assert env.d._sizes(env.repos / "Repo") == {}
    assert not dmod.session._same_dir(str(env.repos / "Repo"), str(env.repos / "repo"))


@pytest.mark.skipif(os.name != "nt", reason="Windows compares names case-blind")
def test_on_windows_names_compare_case_blind(tmp_path):
    assert source.fold("C:/Work/Repo") == source.fold("c:\\work\\repo")


def test_the_rotation_moves_only_when_a_session_is_served(tmp_path, cfg):
    """The reviewer's case: four backlogged sessions, two steps a day, several
    rounds a day and a restart every day. Rounds that serve nobody (the day
    spent) must not move the start, or a session is skipped for days."""
    env = make(tmp_path, cfg, limit=4)
    env.d.run_round()
    for i in range(4):
        write(env, "alpha", SIDS[i], texts(f"s{i}", 4))
    for _ in range(2):
        env.d = distiller(env)                            # the daily restart
        for _ in range(3):
            env.d.run_round()
        env.day.day = env.day.day.fromordinal(env.day.day.toordinal() + 1)
    assert [meta(env, s)["steps"] for s in SIDS[:4]] == [1, 1, 1, 1]


def distill_dir(env) -> Path:
    return Path(env.cfg["paths"]["mainframe_dir"]) / "distill"


def ledger(env) -> list:
    return [json.loads(x) for x in (distill_dir(env) / "attempts.jsonl").read_text("utf-8").splitlines()]


def accounted(env) -> tuple[set, set]:
    """(the reservations the budget counted on its day, those the ledger records for that day)."""
    b = json.loads((distill_dir(env) / "budget.json").read_text("utf-8"))
    want = {f"{b['date']}#{k}" for k in range(1, b["calls"] + 1)}
    return want, {x["reservation"] for x in ledger(env) if str(x.get("reservation")).startswith(b["date"] + "#")}


def test_every_reservation_has_an_id_its_attempt_lines_reference(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA", 1))
    env.d.run_round()
    want, have = accounted(env)
    assert want == have and len(want) == 2
    assert [x["reservation"] for x in ledger(env) if "outcome" in x] == [x["reservation"] for x in ledger(env)
                                                                         if "reserved_at" in x]


def test_a_reservation_whose_line_never_landed_is_recorded_at_restart(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA", 1))
    real = dmod.session._append

    def crash(path, records, *a, **kw):
        if Path(path).name == "attempts.jsonl":
            raise Crash("between the reservation and its line")
        return real(path, records, *a, **kw)
    with monkeypatch.context() as mp:
        mp.setattr(dmod.session, "_append", crash)
        with pytest.raises(Crash):
            env.d.run_round()
    assert env.model.attempts == []
    env.d = distiller(env)
    env.d.run_round()
    want, have = accounted(env)
    assert want == have and len(want) == 3 and env.d.status()["attempts"]["repaired"] == 1


def test_a_torn_last_ledger_line_is_cut_and_its_reservation_recorded(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA", 2))
    env.d.run_round()
    path, budget_file = distill_dir(env) / "attempts.jsonl", distill_dir(env) / "budget.json"
    b = json.loads(budget_file.read_text("utf-8"))
    budget_file.write_text(json.dumps(dict(b, calls=b["calls"] + 1)), encoding="utf-8")   # reserved, then
    with open(path, "ab") as f:
        f.write(b'{"session": "' + SIDS[0].encode() + b'", "reserv')                     # the line torn
    env.d = distiller(env)
    env.d.run_round()
    assert path.read_bytes().endswith(b"\n") and all(isinstance(x, dict) for x in ledger(env))
    want, have = accounted(env)
    assert want == have and env.d.status()["attempts"]["repaired"] == 1


def test_a_missing_ledger_stops_every_call_and_reserves_nothing(tmp_path, cfg):
    env = make(tmp_path, cfg)
    env.d.run_round()
    assert (distill_dir(env) / "attempts.jsonl").read_bytes() == b""       # created with the directory
    (distill_dir(env) / "attempts.jsonl").unlink()
    write(env, "alpha", SIDS[0], texts("AAA", 1))
    env.d = distiller(env)
    env.d.run_round()
    env.d.run_round()
    assert env.model.attempts == [] and not (distill_dir(env) / "attempts.jsonl").exists()
    assert json.loads((distill_dir(env) / "budget.json").read_text("utf-8"))["calls"] == 0
    assert env.d.status()["attempts"]["fault"] == "missing"


def test_a_lost_outcome_line_is_a_fault_in_the_status(tmp_path, cfg, monkeypatch):
    env = make(tmp_path, cfg)
    env.d.run_round()
    write(env, "alpha", SIDS[0], texts("AAA", 1))
    real, refused = dmod.session._append, []

    def refuse(path, records, *a, **kw):
        if Path(path).name == "attempts.jsonl" and "outcome" in records[0] and not refused:
            refused.append(records[0])
            raise OSError(28, "no space")
        return real(path, records, *a, **kw)
    monkeypatch.setattr(dmod.session, "_append", refuse)
    env.d.run_round()
    st = env.d.status()
    assert refused and st["attempts"]["lost"] == 1 and st["last_error"] == "attempts"


def test_a_failed_project_enumeration_keeps_the_baseline(tmp_path, cfg):
    """`absent` and `could not list` differ: a failure must not drop the
    baseline, or a transcript created meanwhile is baselined as old."""
    env = make(tmp_path, cfg)
    env.d.run_round()
    repos = env.d.lanes.repos_dir

    class Unlistable(type(repos)):
        def iterdir(self):
            raise OSError(5, "injected")
    env.d.lanes.repos_dir = Unlistable(repos)
    write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.run_round()
    base = json.loads((distill_dir(env) / "baseline.json").read_text("utf-8"))
    assert "alpha" in base["projects"] and env.model.attempts == []
    env.d.lanes.repos_dir = repos
    assert env.d.run_round() is True and meta(env, SIDS[0])["steps"] == 1


def test_a_lone_copy_of_a_bound_id_elsewhere_is_ambiguous_and_blocks_nothing(tmp_path, cfg):
    env = make(tmp_path, cfg, projects=("alpha", "beta"), allow=("alpha", "beta"))
    env.d.run_round()
    a = write(env, "alpha", SIDS[0], texts("AAA"))
    env.d.run_round()
    away = a.with_name("moved-away.txt")
    a.rename(away)                                        # its own transcript absent for a while
    write(env, "beta", SIDS[0], texts("BBB"))
    env.d.run_round()
    env.d.run_round()
    m = meta(env, SIDS[0])
    assert (m["status"], m["project"], m["steps"]) == ("active", "alpha", 1)
    assert [e["session"] for e in kinds(env, "distill.ambiguous")] == [SIDS[0]]
    assert not any("BBB" in p for p in env.model.prompts)
    away.rename(a)
    env.d.run_round()
    assert meta(env, SIDS[0])["steps"] == 2
