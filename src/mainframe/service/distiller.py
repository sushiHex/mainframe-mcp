"""The distiller in the daemon, shadow mode: the compaction summaries of the
allowlisted projects are distilled as they appear, and nothing is published.

Take-up is by baseline, not by mtime. When a project is enabled, the size of
every transcript it already has is recorded in `distill/baseline.json` before
any of them is read. A transcript is taken up when it is new, or when it grows
past its baseline AND a new complete compaction summary appears past it; it is
then read from its start, because the state is cumulative. A scan that fails
is retried, never recorded as empty: an empty baseline would take up every old
transcript as new.

Each round advances every eligible session by at most one summary, starting
past the last session served, so a long backlog cannot starve the others of
the day's budget. A failing session cools down on its own streak and
deadline; another's success never resets it. Spent budget suspends the work
until the next day, and is not a failure. A call whose process tree cannot
be confirmed gone (`orphan`) halts every launch until the daemon restarts.

The distill directory, `<mainframe_dir>/distill/` (never inside a Git
checkout: the worker refuses to start there):

    sessions/<id>/      one record per session (distill/session.py)
    baseline.json       each enabled project's transcripts at enablement
    budget.json         the day's reserved calls; created with the directory
    attempts.jsonl      every reservation by its id, logged before its call is launched,
                        and its outcome; created with the directory, reconciled with
                        the budget's day at startup
    admissions.json     the last take-up sequence number given to a session
    rotation.json       the last session served: the next round starts past it

Ownership: one worker thread, started by `Daemon._start` and stopped first by
`Daemon._stop`; the daemon keeps `.daemon.lock` until the thread has exited.
Status is an immutable snapshot the worker swaps in after each change, so a
reader never scans or waits. Events and status carry ids, numbers and
categories only: never exception text, which can quote the model's reply.
"""
import copy
import json
import logging
import math
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from mainframe.distill import budget as budget_mod
from mainframe.distill import session, source
from mainframe.distill.runner import claude_call
from mainframe.memory.atomic import write_atomic
from mainframe.service.scheduler import retry_cooldown

logger = logging.getLogger(__name__)
BASELINE_SCHEMA = 1
MIN_WAKE_SECONDS = 1.0
MAX_WAKE_SECONDS = 24 * 3600.0      # the config's bound; Event.wait past threading.TIMEOUT_MAX raises
MODELS = ("haiku", "sonnet")        # extract, audit: part of every session's pin


def _key(path) -> str:
    return source.fold(path)


class Distiller:
    def __init__(self, config: dict, lanes, events, *, call=None, projects_dir=None, today=None,
                 clock=time.monotonic, pin: tuple[str, str] | None = None):
        cfg = config["distill"]
        self.mode, self.allow, self.interval = cfg["mode"], list(cfg["projects"]), 60.0 * cfg["interval_minutes"]
        self.lanes, self.events = lanes, events
        self.root = Path(config["paths"]["mainframe_dir"]) / "distill"
        self.sessions_root = self.root / "sessions"
        self.projects_dir = Path(projects_dir) if projects_dir is not None else Path.home() / ".claude" / "projects"
        self.budget = budget_mod.Budget(self.root / "budget.json", cfg["max_calls_per_day"], clock=today)
        # The code in memory, pinned once: a wheel installed under a running
        # daemon changes the sources on disk, not what this process runs.
        self.pin = pin or session.running_pin(*MODELS)
        self._call, self._clock = call or claude_call, clock
        self.cancel = threading.Event()          # handed to every call: a stop kills the child
        self._stopping = threading.Event()
        self._thread = None
        self._sessions: dict[str, session.Session] = {}
        self._hydrated = False
        self._failures: dict[str, int] = {}
        self._deadline: dict[str, float] = {}
        self._scanned: dict[str, source.Cursor] = {}     # how far a baselined transcript's growth was read
        self._skips: dict[str, int] = {}                 # take-ups that raised, by transcript, and until when
        self._skip: dict[str, float] = {}
        self._projects: list[str] = []
        self._refused: set[str] = set()                  # allowlist names already logged as no project
        self._ambiguous: set[str] = set()                # session ids already reported as found twice
        self._suspended_on = None
        self._last_pass = None
        self._last_error = ""
        self._refused_why = ""                           # why the worker refused to start, a category
        # Why no call is launched any more, until the daemon restarts: "orphan"
        # (a child's tree could not be confirmed gone, and another must never
        # run beside it).
        self._halted = ""
        self._unresolved = False                         # a project lookup failed this round
        self._ledger_path = self.root / "attempts.jsonl"
        self._ledger = {"fault": "", "repaired": 0, "lost": 0, "mismatch": False}
        self._snap_lock = threading.Lock()
        self._snapshot = {"mode": self.mode, "initializing": True, "prompt_version": self.pin[0], "refused": ""}

    # ---- lifecycle ----

    def start(self):
        # Session records hold session text: never inside a Git checkout,
        # where one `git add -A` would commit them (replay refuses the same).
        if session.in_git_checkout(self.root):
            self._refused_why = "git_checkout"
            logger.warning("distiller not started: %s is inside a Git checkout", self.root)
            self._publish_quietly()
            return
        t = threading.Thread(target=self._run, name="distiller", daemon=True)
        t.start()
        self._thread = t            # only a started thread: stop() and release() join it

    def stop(self, timeout=None) -> bool:
        """Ask the worker to stop, cancelling its call; True once it is gone."""
        self._stopping.set()
        self.cancel.set()
        return self.join(timeout)

    def join(self, timeout=None) -> bool:
        t = self._thread
        if t is None:
            return True
        t.join(timeout)
        return not t.is_alive()

    def _run(self):
        while not self._stopping.is_set():
            try:
                worked = self.run_round()
            except Exception as e:        # a defect, or an unreadable sessions directory: retried
                worked = False
                self._last_error = "unreadable" if isinstance(e, OSError) else "internal"
                logger.warning("distiller round failed: %s", type(e).__name__)
                self._publish_quietly()
            if not worked:
                self._stopping.wait(self.wake_in())

    def wake_in(self) -> float:
        """min(interval, the earliest cooldown still ahead)."""
        now = self._clock()
        ahead = [d - now for d in self._deadline.values() if d > now]
        return max(MIN_WAKE_SECONDS, min([self.interval, MAX_WAKE_SECONDS, *ahead]))

    # ---- one round ----

    def run_round(self) -> bool:
        """Take up what appeared, then advance each eligible session by at most
        one summary. True when a summary was committed (more may be waiting)."""
        if not self._hydrated:
            self._hydrate()
        projects = self._resolve()
        self._projects = sorted(projects)
        sizes = self._baseline(projects)
        ready = {n: projects[n] for n in sizes if n in projects}     # a kept baseline's project may be unresolved
        found = source.transcripts(self.projects_dir, ready) if ready else {}
        live = self._unambiguous(found)
        now = self._clock()
        for sid, (name, p) in live.items():
            if sid in self._sessions or self._skip.get(_key(p), -math.inf) > now:
                continue
            try:
                self._take_up(sid, name, p, projects[name], sizes[name])
            except Exception as e:            # one transcript's defect: it cools down, the round goes on
                n = self._skips[_key(p)] = self._skips.get(_key(p), 0) + 1
                self._skip[_key(p)] = now + retry_cooldown(n)
                self._last_error = "internal"
                logger.warning("distiller take-up failed: %s", type(e).__name__)
        active = {sid for sid in live if sid in self._sessions and self._sessions[sid].status == "active"}
        # A cooldown outlives only an eligible session: no other may wake the worker.
        self._deadline = {k: v for k, v in self._deadline.items() if k in active}
        order = sorted(sid for sid in active if self._deadline.get(sid, -math.inf) <= now)
        worked = False
        # A spent budget does not skip the round: every session is still
        # classified (frozen, changed, blocked need no call), and apply_next
        # refuses the step itself before any call.
        if order:
            order = self._rotate(order)
        if order and not self._ledger_path.is_file():
            # Deleted since the directory was made: a reservation would be
            # counted with no line to record it. Nothing runs until it is back.
            self._ledger["fault"], self._last_error = "missing", "attempts"
            order = []
        for sid in order:
            if self._stopping.is_set() or self._halted:
                break
            name, path = live[sid]
            s = self._sessions[sid]
            try:
                o = session.bind(s, name, path, projects[name]) or \
                    session.apply_next(s, self._ask, self.budget, *MODELS, pin=self.pin, attempts=self._record)
            except Exception as e:            # a defect: this session's failure, never the round's
                logger.warning("distiller session failed: %s", type(e).__name__)
                o = session.Outcome("failed", "internal")
            self._note(sid, name, s, o)                   # after the commit: an event never re-runs a step
            self._publish()                               # after the note: its error shows at once
            if o.kind == "step":
                self._served(sid)
            worked |= o.kind == "step"
            if o.kind == "cancelled":
                break
        self._last_pass = datetime.now().isoformat(timespec="seconds")
        self._publish()
        return worked

    def _rotate(self, order: list[str]) -> list[str]:
        """`order` starting with the session owed service: the first one past
        the last session served. It moves only when a session is served (see
        _served), never by a round that served nobody, and it is kept on disk:
        a daemon restarted daily, polling a spent budget several times a day,
        would otherwise skip sessions for days."""
        try:
            last = json.loads((self.root / "rotation.json").read_text(encoding="utf-8")).get("served")
        except (OSError, ValueError, AttributeError):
            last = None                       # fairness only: no file, or an unreadable one, starts over
        k = next((i for i, sid in enumerate(order) if isinstance(last, str) and sid > last), 0)
        return order[k:] + order[:k]

    def _served(self, sid: str):
        try:
            write_atomic(self.root / "rotation.json", json.dumps({"served": sid}))
        except OSError as e:
            logger.warning("distiller rotation not saved: %s", type(e).__name__)

    def _resolve(self) -> dict:
        """{enumerated name: directory} of the allowlisted projects that are
        not excluded. The exclusion is applied to the name the filesystem
        resolves, by its case rules: on Windows `secretrepo` opens
        `SecretRepo`, which `exclude_projects: ["SecretRepo"]` keeps out. A
        name that resolves to no project is refused and never read. One that
        could not be looked up this round is left out of it, and marks the
        round `unresolved`: no baseline is dropped on its account."""
        projects = {}
        self._unresolved = False
        for name in self.allow:
            try:
                found = self.lanes.project(name)
            except OSError:
                self._unresolved = True
                self._last_error = "projects"
                continue
            if found is None:
                if name not in self._refused:
                    self._refused.add(name)
                    logger.warning("distill.projects names no project under repos_dir: %s", name)
                continue
            self._refused.discard(name)
            identity, d = found
            if not self.lanes.excluded(identity, fs_case=True):
                projects[identity] = d
        return projects

    def _unambiguous(self, found: dict) -> dict:
        """{session id: (project, transcript)}, one transcript per id. An id
        found more than once (a copied transcript) never lets discovery order
        pick: the transcript an existing record is bound to wins, and without
        one the id is taken up nowhere. The others are reported once, never read."""
        by_id: dict[str, list] = {}
        for name, paths in found.items():
            for p in paths:
                by_id.setdefault(p.stem, []).append((name, p))
        live = {}
        for sid, places in by_id.items():
            s = self._sessions.get(sid)
            # A valid record's binding wins, even while its own transcript is
            # absent: a lone copy of its id elsewhere is never bound to it.
            bound = [(n, p) for n, p in places if s is not None and s.meta.get("project") == n
                     and s.meta.get("transcript") == source._path(p)]
            if len(places) == 1 and (bound or s is None or s.blocked):
                live[sid] = places[0]
                self._ambiguous.discard(sid)
                continue
            if bound:
                live[sid] = bound[0]
            if sid not in self._ambiguous:
                self._ambiguous.add(sid)
                self._emit("distill.ambiguous", None, session=sid, copies=len(places), bound=bool(bound))
        return live

    def _ask(self, model: str, prompt: str) -> dict:
        return self._call(model, prompt, cancel=self.cancel)

    # ---- the attempt ledger ----

    def _record(self, line: dict):
        """One ledger line, appended to the file made with the directory and
        never created here. A failure is raised (a reservation line that
        cannot land stops its call) and shown: an outcome line lost is
        counted, because nothing can write it again."""
        try:
            session._append(self._ledger_path, [line], create=False)
        except OSError as e:
            self._ledger["fault"] = "missing" if isinstance(e, FileNotFoundError) else "unwritable"
            self._last_error = "attempts"
            if "outcome" in line:
                self._ledger["lost"] += 1
            raise
        self._ledger["fault"] = ""

    def _reconcile(self):
        """At startup: a torn last line (a crash mid-append) is cut, and every
        reservation the budget counted on its day gets a line. A crash between
        a reservation and its line, which comes before the call, leaves a
        reservation whose call was never launched: it is recorded as
        `unrecorded`. Lines the budget does not account for are a mismatch,
        shown in the status; nothing is removed."""
        try:
            with open(self._ledger_path, "r+b") as f:
                data = f.read()
                end = data.rfind(b"\n") + 1
                if end != len(data):
                    f.truncate(end)
                    f.flush()
                    os.fsync(f.fileno())
        except FileNotFoundError:
            self._ledger["fault"] = "missing"
            return
        except OSError:
            self._ledger["fault"] = "unwritable"
            return
        seen = set()
        for raw in data[:end].splitlines():
            try:
                rid = json.loads(raw).get("reservation")
            except (ValueError, RecursionError, AttributeError):
                self._ledger["mismatch"] = True
                continue
            if isinstance(rid, str):
                seen.add(rid)
        stored = self.budget.stored()
        if stored is None:
            return
        day = stored[0].isoformat()
        want = [f"{day}#{k}" for k in range(1, stored[1] + 1)]
        if any(r.startswith(day + "#") and r not in want for r in seen):
            self._ledger["mismatch"] = True
        missing = [r for r in want if r not in seen]
        if missing:
            try:
                session._append(self._ledger_path, [{"reservation": r, "outcome": "unrecorded",
                                                     "repaired_at": session._now()} for r in missing], create=False)
            except OSError:
                self._ledger["fault"] = "unwritable"
                return
            self._ledger["repaired"] += len(missing)
            logger.warning("distiller ledger: %d reservations recorded at startup", len(missing))

    def _hydrate(self):
        ids, other = session.scan(self.sessions_root)
        # The budget and the ledger are created with the distill directory,
        # and only then: one missing beside a baseline or a session was
        # deleted, and fails closed rather than granting a fresh start.
        if not (ids or other or (self.root / "baseline.json").exists()):
            self.root.mkdir(parents=True, exist_ok=True)
            self.budget.create()
            if not self._ledger_path.exists():
                write_atomic(self._ledger_path, "")
        self._reconcile()
        for sid in ids:
            try:
                s = session.recover(self.sessions_root, sid)
            except Exception as e:   # one ledger's defect blocks that ledger, never the worker
                s = session.Session(self.sessions_root / sid, {}, None, blocked=f"unreadable: {type(e).__name__}")
            self._sessions[sid] = s
            if s.blocked:            # its own values failed validation: only the directory's name is reported
                self._emit("distill.blocked", None, session=sid, reason=s.blocked)
        self._hydrated = True
        self._publish()

    def _note(self, sid: str, project: str, s: session.Session, o: session.Outcome):
        if o.kind in ("step", "idle"):
            self._failures.pop(sid, None)
            self._deadline.pop(sid, None)
        if o.kind == "step":
            self._emit("distill.step", project, session=sid, summary=o.summary,
                       live=len(s.state["accepted"]), pending=len(s.state["pending"]))
        elif o.kind == "failed" and o.category == "budget" and not o.summary:
            self._suspend()                   # refused before any call: the budget's fault, not the session's
        elif o.kind == "failed" and o.category == "orphan":
            self._halted = self._last_error = "orphan"
            logger.warning("distiller halted: a call's process tree could not be confirmed gone")
            self._emit("distill.orphan", project, session=sid, summary=o.summary)
        elif o.kind == "failed":
            # retry_cooldown floors at 60 s even for 0 failures: only a real streak cools down.
            n = self._failures[sid] = self._failures.get(sid, 0) + 1
            self._deadline[sid] = self._clock() + retry_cooldown(n)
            self._last_error = o.category
            self._emit("distill.failed", project, session=sid, category=o.category, summary=o.summary,
                       failures=n)
        elif o.kind == "exhausted":
            self._suspend()
        elif o.kind == "changed":
            self._emit("distill.changed", project, session=sid, steps=s.meta.get("steps"))
        elif o.kind == "blocked":
            self._emit("distill.blocked", project, session=sid, reason=o.category)

    def _suspend(self):
        if self.budget.fault:                 # unreadable or unwritable: someone must look
            self._last_error = "budget"
            return
        today = self.budget.today()
        if self._suspended_on != today:
            self._suspended_on = today
            self._emit("distill.budget", None, day=today.isoformat(), limit=self.budget.limit,
                       remaining=self.budget.remaining(), clock_skew=self.budget.clock_skew)

    def _emit(self, kind: str, project, **detail):
        try:
            self.events.emit(kind, project=project, **detail)
        except Exception as e:
            logger.warning("distiller event %s not recorded: %s", kind, type(e).__name__)

    # ---- take-up ----

    def _read_baseline(self) -> dict | None:
        """{project: {transcript key: size}}; None when the file cannot be
        trusted, which stops all take-up rather than starting over."""
        try:
            obj = json.loads((self.root / "baseline.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            return None
        projects = obj.get("projects") if isinstance(obj, dict) and obj.get("schema") == BASELINE_SCHEMA else None
        if not (isinstance(projects, dict) and all(
                isinstance(v, dict) and all(type(n) is int for n in v.values()) for v in projects.values())):
            return None
        return projects

    def _baseline(self, projects: dict) -> dict:
        """{project: its baseline} for every enabled project whose baseline is
        on disk; a project just enabled gets one first. A project dropped from
        the allowlist loses its baseline, and is baselined again if re-enabled."""
        base = self._read_baseline()
        if base is None:
            self._last_error = "baseline"
            return {}
        before = set(base)
        for name in projects:
            if name not in base:
                sizes = self._sizes(projects[name])
                if sizes is None:
                    self._last_error = "baseline"
                else:
                    base[name] = sizes
        if not self._unresolved:          # a lookup that failed is not a project dropped
            for name in [n for n in base if n not in projects]:
                del base[name]
        if set(base) != before:
            try:
                write_atomic(self.root / "baseline.json", json.dumps({"schema": BASELINE_SCHEMA, "projects": base}))
            except OSError:
                self._last_error = "baseline"
                return {n: base[n] for n in before if n in projects}
        return base

    def _sizes(self, project_path) -> dict | None:
        """Every transcript in the project's directory with its size, by stat
        alone; None when the scan fails (retried on the next round)."""
        want = source.fold(source.encode(project_path))
        try:
            if not self.projects_dir.is_dir():
                return None
            out = {}
            for d in self.projects_dir.iterdir():
                if source.fold(d.name) == want and d.is_dir():
                    # os.scandir, not Path.glob: glob swallows a directory it
                    # cannot list, and an empty baseline makes every old
                    # transcript look new. A project with no directory yet
                    # has no transcripts; one that cannot be listed is retried.
                    with os.scandir(d) as entries:
                        for e in entries:
                            if os.path.normcase(e.name).endswith(".jsonl") and e.is_file():
                                out[_key(Path(e.path))] = e.stat().st_size
            return out
        except OSError:
            return None

    def _take_up(self, sid: str, project: str, path: Path, project_path: Path, sizes: dict):
        key = _key(path)
        if not session.is_session_id(sid):     # not a main-thread transcript of ours
            return
        if key in sizes and not self._grew(path, key, sizes[key]):
            return
        try:
            admission = self._admit()
            s = session.create(self.sessions_root, sid, project, path, pin=self.pin, cwd=project_path,
                               admission=admission)
        except session.NotOwned:              # replaced since discovery by another project's transcript
            return
        except FileExistsError:
            s = session.recover(self.sessions_root, sid)
        except OSError:
            self._last_error = "io"
            return
        self._sessions[sid] = s
        self._scanned.pop(key, None)
        self._skips.pop(key, None), self._skip.pop(key, None)

    def _admit(self) -> int:
        """The next take-up's sequence number, persisted before the session is
        created (a failed creation leaves a gap, never a repeat). The
        experiment selects sessions by it; it never goes back, even if the
        file is lost, past any number a session already holds."""
        path = self.root / "admissions.json"
        try:
            last = json.loads(path.read_text(encoding="utf-8")).get("last", 0)
        except FileNotFoundError:
            last = 0
        except (OSError, ValueError, AttributeError) as e:
            raise OSError("admissions.json unreadable") from e
        held = [s.meta.get("admission") for s in self._sessions.values()]
        n = max([last if type(last) is int else 0, *(a for a in held if type(a) is int)]) + 1
        write_atomic(path, json.dumps({"last": n}))
        return n

    def _grew(self, path: Path, key: str, size: int) -> bool:
        """Has a complete summary been appended past the baseline? Only the
        growth is read, and each byte of it once."""
        try:
            if path.stat().st_size <= size:
                return False
            pairs, end = source.checkpoints(path, self._scanned.get(key) or source.cursor_at(path, size))
        except source.TranscriptChanged:
            self._scanned.pop(key, None)
            return False
        except OSError:
            return False
        # Advanced only past growth with no summary: a summary found here
        # stays the trigger until the take-up it starts has succeeded.
        if not pairs:
            self._scanned[key] = end
        return bool(pairs)

    # ---- status ----

    def _publish(self):
        counts = dict.fromkeys(session.STATUSES, 0)
        live = pending = steps = 0
        today = self.budget.today().isoformat()
        for s in self._sessions.values():
            counts[s.status] += 1
            if s.blocked:            # its values failed validation: none of them is counted
                continue
            if s.status == "active" and s.state is not None:
                live, pending = live + len(s.state["accepted"]), pending + len(s.state["pending"])
            if s.meta["step_date"] == today:
                steps += s.meta["steps_on_date"]
        remaining = self.budget.remaining()
        fault = self.budget.fault
        snap = {"mode": self.mode, "projects": list(self._projects), "initializing": not self._hydrated,
                "sessions": counts, "live": live, "pending": pending, "steps_today": steps,
                "calls_today": None if fault else self.budget.limit - remaining,
                "budget": {"limit": self.budget.limit, "remaining": remaining,
                           "suspended": remaining < budget_mod.STEP_CALLS, "fault": fault},
                "clock_skew": self.budget.clock_skew, "last_pass": self._last_pass,
                "last_error": self._last_error, "prompt_version": self.pin[0], "refused": self._refused_why,
                "halted": self._halted, "attempts": dict(self._ledger)}
        with self._snap_lock:
            self._snapshot = snap

    def _publish_quietly(self):
        try:
            self._publish()
        except Exception as e:
            logger.warning("distiller status not refreshed: %s", type(e).__name__)

    def status(self) -> dict:
        with self._snap_lock:
            snap = copy.deepcopy(self._snapshot)
        snap["worker_alive"] = self._thread is not None and self._thread.is_alive()
        return snap
