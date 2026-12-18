"""One session's distillation on disk, advanced one summary at a time.

The record is replay's layout; `export` copies its committed part out for
the gate's tools, which read every file they find:

    <id>/session.json               the commit point (schema 1)
    <id>/summaries/summary-NNN.md   each summary as the model saw it, scrubbed
    <id>/run-1/calls.jsonl          every call of every committed step, replies in full
    <id>/run-1/steps.jsonl          one line per committed step
    <id>/run-1/state-NN.json        the state after step NN, named by session.json
    <id>/run-1/state.json           a copy of it, refreshed after every commit

A step writes its summary and state under new names, appends its lines, then
rewrites session.json naming them, with the cursor just past that summary:
that one atomic write commits it. A crash before it leaves the old commit in
force and the summary runs again (its calls repeat, already counted by the
budget); what a crashed commit left is cut off at the next recovery (the
worker's, at startup) or step.
A record that does not validate is blocked and kept as it is, never started
again from empty: the state is cumulative.
"""
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from mainframe.core import secrets as secrets_mod
from mainframe.core.secrets import scrub_secrets
from mainframe.distill import loop, runner, source
from mainframe.memory.atomic import write_atomic

SCHEMA = 1
STATUSES = ("active", "blocked", "changed", "frozen")
RUN = "run-1"
ATTEMPTS = 2            # one retry: a transient failure is common, a second is not
_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_STATE_KEYS = frozenset(loop.new_state())


class CallFailed(Exception):
    def __init__(self, message: str, category: str):
        super().__init__(message)
        self.category = category


class Cancelled(Exception):
    """The call was cancelled (the daemon is stopping): never retried."""


class Exhausted(Exception):
    """The budget refused a call: the step waits, it has not failed."""


# --- the per-call policy, shared with replay -------------------------------

def ask(call, model: str, which: str, n: int, prompt: str, record, reserve=None, attempts=None) -> str:
    """The reply text of a good call. Each attempt is reserved first, when a
    budget is given, and recorded; a failed call and a reply the loop cannot
    parse both count. `attempts(line)`, when given, logs each reservation
    before its call is launched (a failure there stops the call: it raises),
    then the attempt's outcome, both naming the reservation's id."""
    for attempt in range(1, ATTEMPTS + 1):
        rid = None
        if reserve is not None:
            rid = reserve()
            if not rid:
                raise Exhausted(f"summary {n} {which}")
        if attempts is not None:
            attempts({"pass": which, "model": model, "attempt": attempt, "reservation": rid, "reserved_at": _now()})
        r = call(model, prompt)
        error, category = (r["error"] or "failed"), "call"
        if r["ok"]:
            try:
                loop.parse(r["text"], loop.OPS[which])
                error = ""
            except loop.BadReply:            # a category: the reply itself is kept only in calls.jsonl
                error, category = "bad_reply", "bad_reply"
        if attempts is not None:
            try:
                attempts({"pass": which, "model": model, "attempt": attempt, "reservation": rid,
                          "outcome": "ok" if not error else ("bad_reply" if category == "bad_reply" else r["error"])})
            except OSError:
                pass                        # the ledger's writer reports it; the reservation line accounts for the call
        record({"summary": n, "pass": which, "model": model, "ok": not error, "cost_usd": r["cost_usd"],
                "error": error, "reply": r["text"] if r["ok"] else None})
        if not error:
            return r["text"]
        if r["error"] == "cancelled":
            raise Cancelled(f"summary {n} {which}")
        if r["error"] == "orphan":          # a child may still run: never a second one beside it
            raise CallFailed(f"summary {n} {which}: orphan", "orphan")
        if r["error"] == "too_big":         # a runaway answer is not transient: never asked twice
            raise CallFailed(f"summary {n} {which}: too_big", "too_big")
    # The state is cumulative: a summary skipped would silently change every later one.
    raise CallFailed(f"summary {n} {which}: {error}", category)


def run_step(state: dict, text: str, n: int, call, record, extract_model: str, audit_model: str,
             reserve=None, attempts=None) -> tuple[dict, dict]:
    return loop.step(state, text, n, lambda p: ask(call, extract_model, "extract", n, p, record, reserve, attempts),
                     lambda p: ask(call, audit_model, "audit", n, p, record, reserve, attempts))


def step_line(n: int, state: dict, report: dict) -> dict:
    return {"summary": n, **report, "live": len(state["accepted"]), "pending": len(state["pending"])}


def summary_name(n: int) -> str:
    # Three digits: the gate's tools sort by name, and summary-100 must not sort before summary-11.
    return f"summary-{n:03d}.md"


def write_summary(directory: Path, n: int, s: source.Summary, text: str):
    write_atomic(Path(directory) / summary_name(n), f"<!-- {s.timestamp} {s.uuid} -->\n{text}")


def in_git_checkout(path) -> bool:
    path = Path(path).resolve()
    return any((p / ".git").exists() for p in (path, *path.parents))


def new_output(out) -> Path:
    """A new directory outside any Git checkout: what is written there holds
    session text."""
    out = Path(out).resolve()
    if in_git_checkout(out):
        raise ValueError(f"{out} is inside a Git checkout; it would hold session text")
    if out.exists():
        raise ValueError(f"{out} already exists; it is never overwritten")
    out.mkdir(parents=True)
    return out


def _append(path: Path, records, create: bool = True) -> int:
    """Appends JSON lines, durably; returns the file's new length. With
    create=False a missing file is FileNotFoundError, never a new empty one."""
    flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0) | (os.O_CREAT if create else 0)
    with os.fdopen(os.open(path, flags, 0o666), "ab") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
        return f.tell()


def _truncate(path: Path, size: int):
    """Cuts off what a crashed commit appended past the committed length."""
    try:
        with open(path, "r+b") as f:
            if f.seek(0, 2) > size:
                f.truncate(size)
    except FileNotFoundError:
        if size:
            raise


def _source_sha256(module) -> str:
    """A module's source, line endings aside, as a checkout's."""
    return hashlib.sha256(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def loop_sha256() -> str:
    """The rules that apply replies: replay's label for a run."""
    return _source_sha256(loop)


def running_pin(extract_model: str = "haiku", audit_model: str = "sonnet") -> tuple[str, str]:
    """(prompt version, pin_sha256): everything that shapes what a step does
    with a summary. The loop's source, the child's system prompt and
    isolation arguments, the model names and the scrubber's source: a session
    is continued only by the code that started it."""
    parts = {"loop": _source_sha256(loop), "scrubber": _source_sha256(secrets_mod), "system": runner.SYSTEM,
             "extract": runner.isolated_args(extract_model), "audit": runner.isolated_args(audit_model)}
    return loop.PROMPT_VERSION, hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# --- the record ------------------------------------------------------------

@dataclass(frozen=True)
class Outcome:
    kind: str               # step idle exhausted failed cancelled changed frozen blocked
    category: str = ""      # for failed: call bad_reply io unreadable budget
    summary: int = 0
    report: dict | None = None


@dataclass
class Session:
    dir: Path
    meta: dict              # session.json as committed; {} when it could not be read
    state: dict | None
    blocked: str = ""       # why load refused the record; it stays on disk as found

    @property
    def status(self) -> str:
        return "blocked" if self.blocked else self.meta["status"]

    @property
    def run(self) -> Path:
        return self.dir / RUN

    def cursor(self) -> source.Cursor:
        c = self.meta["cursor"]
        return source.Cursor(c["offset"], c["head"], c["tail"], frozenset(c["seen"]))


def _cursor(c: source.Cursor) -> dict:
    return {"offset": c.offset, "head": c.head, "tail": c.tail, "seen": sorted(c.seen)}


class NotOwned(Exception):
    """The transcript's own recorded cwd is not the project's path."""


def _same_dir(a: str, b: str) -> bool:
    return source.fold(a) == source.fold(b)


def _identity(f) -> dict:
    size = f.seek(0, 2)
    return {"size_at_takeup": size, "head": source._fingerprint(f, 0, min(size, source._EDGE))}


def _foreign(meta: dict, f) -> str:
    """Why the open transcript `f` is not the one this record took up, or "".
    Asked of the handle the step then reads: the file verified is the file read."""
    ident = meta["identity"]
    window = min(ident["size_at_takeup"], source._EDGE)
    if f.seek(0, 2) < window or source._fingerprint(f, 0, window) != ident["head"]:
        return "transcript identity differs"
    if not _same_dir(source.cwd_of(f), meta["cwd"]):
        return "transcript cwd differs"
    return ""


def scan(root) -> tuple[list[str], list[str]]:
    """(session ids, every other name): the sessions directory holds nothing else."""
    root = Path(root)
    if not root.is_dir():
        return [], []
    ids, other = [], []
    for p in sorted(root.iterdir(), key=lambda p: p.name):
        (ids if _ID.fullmatch(p.name) and p.is_dir() else other).append(p.name)
    return ids, other


def create(root, session_id: str, project: str, transcript, pin: tuple[str, str] | None = None, *,
           cwd, admission: int = 0) -> Session:
    """A new, empty record; refuses an id that exists, whatever its state,
    and a transcript whose own cwd is not `cwd`, the project's path: checked
    on the handle its identity is taken from (NotOwned). `admission` is the
    worker's take-up sequence number; with `taken_up_at` (UTC) it is what the
    experiment selects sessions by."""
    if not isinstance(session_id, str) or not _ID.fullmatch(session_id):
        raise ValueError(f"not a session id: {session_id!r}")
    root = Path(root)
    final = root / session_id
    if final.exists():
        raise FileExistsError(final)
    with open(transcript, "rb") as f:
        if not _same_dir(source.cwd_of(f), cwd):
            raise NotOwned(session_id)
        ident = _identity(f)
    prompt_version, pin_sha256 = pin or running_pin()
    meta = {"schema": SCHEMA, "session": session_id, "project": project, "transcript": source._path(transcript),
            "cwd": source._path(cwd), "taken_up_at": _now(), "admission": admission,
            "identity": ident, "prompt_version": prompt_version, "pin_sha256": pin_sha256,
            "cursor": _cursor(source.Cursor()), "steps": 0, "state": None, "logs": {"calls": 0, "steps": 0},
            "step_date": None, "steps_on_date": 0, "status": "active", "reason": ""}
    # Built aside and renamed into place: a creation that dies half-way never
    # leaves a session directory without its session.json.
    tmp = root / f".{session_id}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "summaries").mkdir(parents=True)
    (tmp / RUN).mkdir()
    write_atomic(tmp / "session.json", json.dumps(meta, indent=1))
    os.rename(tmp, final)
    return Session(final, meta, loop.new_state())


def is_session_id(name) -> bool:
    return isinstance(name, str) and _ID.fullmatch(name) is not None


def _n(v) -> bool:
    return type(v) is int and v >= 0


def _invalid(meta, session_id: str, project, transcript) -> str:
    if not isinstance(meta, dict):
        return "session.json is not an object"
    if meta.get("schema") != SCHEMA:
        return "unknown schema"
    if meta.get("session") != session_id:
        return "names another session"
    cur, ident, logs, steps = meta.get("cursor"), meta.get("identity"), meta.get("logs"), meta.get("steps")
    texts = ("project", "transcript", "cwd", "taken_up_at", "prompt_version", "pin_sha256", "reason")
    if not (all(isinstance(meta.get(k), str) for k in texts)
            and meta.get("status") in STATUSES and _n(steps) and _n(meta.get("steps_on_date"))
            and _n(meta.get("admission"))
            and (meta.get("step_date") is None or isinstance(meta["step_date"], str))
            and isinstance(ident, dict) and _n(ident.get("size_at_takeup")) and isinstance(ident.get("head"), str)
            and isinstance(logs, dict) and _n(logs.get("calls")) and _n(logs.get("steps"))
            and isinstance(cur, dict) and _n(cur.get("offset")) and isinstance(cur.get("head"), str)
            and isinstance(cur.get("tail"), str) and isinstance(cur.get("seen"), list)
            and all(isinstance(u, str) for u in cur["seen"])):
        return "malformed session.json"
    if len(set(cur["seen"])) != len(cur["seen"]) or len(cur["seen"]) != steps:
        return "cursor does not match the steps"
    if meta.get("state") != (f"state-{steps:02d}.json" if steps else None):
        return "state does not match the steps"
    if project is not None and meta["project"] != project:
        return "bound to another project"
    if transcript is not None and meta["transcript"] != source._path(transcript):
        return "bound to another transcript"
    return ""


def _items(d, rev: bool) -> bool:
    return isinstance(d, dict) and all(
        isinstance(v, dict) and v.get("id") == k and isinstance(v.get("statement"), str)
        and (not rev or type(v.get("rev")) is int) for k, v in d.items())


def _bad_state(state) -> bool:
    """Not of the loop's shape: one wrong value (`accepted: null`) would break
    every later step and every status snapshot."""
    if not (isinstance(state, dict) and set(state) == _STATE_KEYS):
        return True
    seq = state["seq"]
    return not (_items(state["accepted"], rev=True) and _items(state["pending"], rev=False)
                and all(isinstance(state[k], list) and all(isinstance(x, dict) for x in state[k])
                        for k in ("retired", "rejected"))
                and isinstance(seq, dict) and set(seq) == {"A", "P"} and all(_n(v) for v in seq.values()))


def _committed_lines(path: Path, length: int) -> list | None:
    """The log's committed prefix as JSON objects, or None unless it ends at
    a line end exactly at `length` and every line parses."""
    if not length:
        return []
    try:
        with open(path, "rb") as f:
            data = f.read(length)
    except FileNotFoundError:
        return None
    if len(data) != length or not data.endswith(b"\n"):
        return None
    try:
        lines = [json.loads(x) for x in data.decode("utf-8").split("\n")[:-1]]
    except ValueError:
        return None
    return lines if all(isinstance(x, dict) for x in lines) else None


def _bad_logs(run: Path, meta: dict) -> str:
    """The committed lines are exactly the committed steps: one step line per
    summary, numbered 1..steps, and one good extract and one good audit reply
    for each, as the gate's rebuild needs. A committed length moved (a 0
    would let the next commit cut the whole history) fails here."""
    steps = meta["steps"]
    step_lines = _committed_lines(run / "steps.jsonl", meta["logs"]["steps"])
    calls = _committed_lines(run / "calls.jsonl", meta["logs"]["calls"])
    if step_lines is None or calls is None:
        return "committed lines missing or malformed"
    if [x.get("summary") for x in step_lines] != list(range(1, steps + 1)):
        return "step lines do not match the steps"
    # Types first: a value of the wrong type must fail here, never in the count.
    if not all(type(c.get("summary")) is int and 1 <= c["summary"] <= steps
               and c.get("pass") in ("extract", "audit") for c in calls):     # compared, never hashed
        return "call lines do not match the steps"
    good = Counter((c["summary"], c.get("pass")) for c in calls
                   if c.get("ok") is True and isinstance(c.get("reply"), str))
    if good != Counter((n, p) for n in range(1, steps + 1) for p in ("extract", "audit")):
        return "call lines do not match the steps"
    return ""


def load(root, session_id: str, project: str | None = None, transcript=None) -> Session:
    """The committed record, or one marked blocked with the reason; never
    raises for what is on disk, and never writes: safe for any reader beside
    the worker. What an uncommitted step left is simply not read."""
    return _load(root, session_id, project, transcript)


def recover(root, session_id: str, project: str | None = None, transcript=None) -> Session:
    """`load`, then, for a valid record, what an uncommitted step left is cut
    off at once, so the files on disk are the commit whether or not another
    step ever runs. The writer's call: only the worker recovers."""
    s = _load(root, session_id, project, transcript)
    if not s.blocked:
        _tidy(s)
    return s


def _load(root, session_id: str, project, transcript) -> Session:
    d = Path(root) / str(session_id)
    if not isinstance(session_id, str) or not _ID.fullmatch(session_id):
        return Session(d, {}, None, blocked="not a session id")
    meta = {}
    try:
        meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        why = _invalid(meta, session_id, project, transcript)
        if why:
            return Session(d, meta if isinstance(meta, dict) else {}, None, blocked=why)
        state = loop.new_state()
        if meta["steps"]:
            state = json.loads((d / RUN / meta["state"]).read_text(encoding="utf-8"))
            if _bad_state(state):
                return Session(d, meta, None, blocked="malformed state")
        if not all((d / "summaries" / summary_name(n)).is_file() for n in range(1, meta["steps"] + 1)):
            return Session(d, meta, None, blocked="summary missing")     # every one: the gate rebuilds from all
        why = _bad_logs(d / RUN, meta)
        if why:
            return Session(d, meta, None, blocked=why)
    except Exception as e:      # RecursionError from a deep value included: one bad ledger, never the caller
        return Session(d, meta if isinstance(meta, dict) else {}, None, blocked=f"unreadable: {type(e).__name__}")
    return Session(d, meta, state)


def _snapshot(s: Session) -> dict:
    """{relative path: bytes} of the committed record only: the summaries
    1..steps, the log prefixes the commit names, its state."""
    meta, steps = s.meta, s.meta["steps"]
    files = {"session.json": json.dumps(meta, indent=1).encode("utf-8")}
    for n in range(1, steps + 1):
        files[f"summaries/{summary_name(n)}"] = (s.dir / "summaries" / summary_name(n)).read_bytes()
    for log in ("calls", "steps"):
        body = b""
        if meta["logs"][log]:
            with open(s.run / f"{log}.jsonl", "rb") as f:
                body = f.read(meta["logs"][log])
        files[f"{RUN}/{log}.jsonl"] = body
    files[f"{RUN}/state.json"] = json.dumps(s.state, indent=1, ensure_ascii=False).encode("utf-8")
    return files


def _rebuilt(files: dict, steps: int) -> list[dict]:
    """The state after each step 0..steps, rebuilt as the gate's rebuild.py
    does: each summary's recorded extract and audit replies through
    loop.step."""
    replies = {}
    for raw in files[f"{RUN}/calls.jsonl"].splitlines():
        c = json.loads(raw)
        if c.get("ok") is True:
            replies[(c["summary"], c["pass"])] = c["reply"]
    states = [loop.new_state()]
    for n in range(1, steps + 1):
        text = files[f"summaries/{summary_name(n)}"].decode("utf-8").split("\n", 1)[1]
        state = json.loads(json.dumps(states[-1]))          # a copy: each step's state is kept
        state, _ = loop.step(state, text, n, lambda _p, r=replies[(n, "extract")]: r,
                             lambda _p, r=replies[(n, "audit")]: r)
        states.append(state)
    return states


def _cut(files: dict, meta: dict, state: dict, until: datetime) -> dict:
    """`files` as the record stood at `until`: the steps whose commit time is
    at or before it, their summaries and log lines, and the state after the
    last of them, rebuilt from the recorded replies. The rebuild must
    reproduce the committed state at the end, or nothing is exported."""
    if until.tzinfo is None:
        raise ValueError("--until must be a UTC time, with its zone")
    step_lines = files[f"{RUN}/steps.jsonl"].splitlines(keepends=True)
    k = 0
    for raw in step_lines:
        at = json.loads(raw).get("committed_at")
        if not isinstance(at, str):
            raise ValueError("a step has no commit time")
        if datetime.fromisoformat(at) > until:
            break
        k += 1
    states = _rebuilt(files, meta["steps"])
    if json.dumps(states[-1], sort_keys=True) != json.dumps(state, sort_keys=True):
        raise ValueError("the recorded replies do not rebuild the committed state")
    calls = b"".join(raw for raw in files[f"{RUN}/calls.jsonl"].splitlines(keepends=True)
                     if json.loads(raw)["summary"] <= k)
    steps = b"".join(step_lines[:k])
    cut = {rel: body for rel, body in files.items() if not rel.startswith("summaries/")}
    for n in range(1, k + 1):
        cut[f"summaries/{summary_name(n)}"] = files[f"summaries/{summary_name(n)}"]
    cut[f"{RUN}/calls.jsonl"], cut[f"{RUN}/steps.jsonl"] = calls, steps
    cut[f"{RUN}/state.json"] = json.dumps(states[k], indent=1, ensure_ascii=False).encode("utf-8")
    # The cut's own session.json: what a reader needs to know it is a cut.
    # The cursor of step k is not kept by the record, so none is claimed.
    cut["session.json"] = json.dumps(dict(meta, steps=k, state=f"state-{k:02d}.json" if k else None,
                                          logs={"calls": len(calls), "steps": len(steps)}, cursor=None,
                                          export_until=until.isoformat()), indent=1).encode("utf-8")
    return cut


def export(root, session_id: str, out, until: datetime | None = None) -> Path:
    """`<out>/<session id>/`: the session's committed record and nothing
    else, in replay's layout, for the gate's tools; `out` must be new and
    outside any Git checkout. Read-only, so it is safe beside a running
    worker: a commit only appends past the lengths read, and one that prunes
    the state being read is retried. A blocked record is refused. With
    `until` (aware), only the steps committed at or before it."""
    for _ in range(3):
        s = load(root, session_id)
        if s.blocked:
            why = s.blocked
            continue
        try:
            files = _snapshot(s)
            break
        except FileNotFoundError:
            why = "changed while it was read"
    else:
        raise ValueError(f"session {session_id} cannot be exported: {why}")
    if until is not None:
        files = _cut(files, s.meta, s.state, until)
    d = new_output(out) / session_id
    for rel, body in files.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(body)
    return d


def _save(s: Session, meta: dict):
    write_atomic(s.dir / "session.json", json.dumps(meta, indent=1))
    s.meta = meta


def _mark(s: Session, status: str, reason: str) -> Outcome:
    try:
        _save(s, dict(s.meta, status=status, reason=reason))
    except OSError:
        return Outcome("failed", "io")
    return Outcome(status, reason)


_SUMMARY = re.compile(r"summary-(\d+)\.md")


def _tidy(s: Session):
    """The files on disk made the commit: log lines and summaries an
    uncommitted step left are cut, older states pruned, state.json the
    committed state. Done at load and before every step, so a crash on
    either side of a commit heals without another step."""
    name, logs = s.meta["state"], s.meta["logs"]
    try:
        _truncate(s.run / "calls.jsonl", logs["calls"])
        _truncate(s.run / "steps.jsonl", logs["steps"])
        for p in (s.dir / "summaries").iterdir():
            m = _SUMMARY.fullmatch(p.name)
            if m and int(m.group(1)) > s.meta["steps"]:
                p.unlink()
        for p in s.run.glob("state-*.json"):
            if p.name != name:
                p.unlink()
        if name:
            body = (s.run / name).read_bytes()
            current = s.run / "state.json"
            if not current.is_file() or current.read_bytes() != body:
                write_atomic(current, body.decode("utf-8"))
    except OSError:
        pass                                    # derived only: the next step retries


def _commit(s: Session, n: int, summary: source.Summary, text: str, state: dict, report: dict,
            calls: list, checkpoint: source.Cursor, today: str):
    logs = s.meta["logs"]
    _truncate(s.run / "calls.jsonl", logs["calls"])
    _truncate(s.run / "steps.jsonl", logs["steps"])
    write_summary(s.dir / "summaries", n, summary, text)
    name = f"state-{n:02d}.json"
    write_atomic(s.run / name, json.dumps(state, indent=1, ensure_ascii=False))
    calls_end = _append(s.run / "calls.jsonl", calls)
    steps_end = _append(s.run / "steps.jsonl", [dict(step_line(n, state, report), committed_at=_now())])
    on_date = s.meta["steps_on_date"] + 1 if s.meta["step_date"] == today else 1
    _save(s, dict(s.meta, steps=n, state=name, cursor=_cursor(checkpoint),         # the commit
                  logs={"calls": calls_end, "steps": steps_end}, step_date=today, steps_on_date=on_date))
    s.state = state
    _tidy(s)


def bind(s: Session, project: str, transcript, cwd) -> Outcome | None:
    """None when `transcript` of `project`, at path `cwd`, is the one this
    record took up; otherwise the record is marked blocked and kept. The file
    itself is verified by apply_next, on the handle it reads."""
    if s.blocked or s.meta["status"] != "active":
        return None
    why = ""
    if s.meta["project"] != project:
        why = "bound to another project"
    elif s.meta["transcript"] != source._path(transcript):
        why = "bound to another transcript"
    elif not _same_dir(s.meta["cwd"], cwd):
        why = "bound to another project path"
    return _mark(s, "blocked", why) if why else None


def apply_next(s: Session, call, budget, extract_model: str = "haiku", audit_model: str = "sonnet",
               pin: tuple[str, str] | None = None, attempts=None) -> Outcome:
    """Apply the next summary of the session's transcript, if any, and commit
    it. `call(model, prompt)` is `claude_call`'s shape; every attempt is
    reserved on `budget` first, then recorded by `attempts(line)` (the
    worker's ledger, shared by every session; it raises OSError when it
    cannot) before it is launched, so calls whose step never commits are
    accounted for too."""
    if s.blocked:
        return Outcome("blocked", s.blocked)
    if s.meta["status"] != "active":
        return Outcome(s.meta["status"], s.meta["reason"])
    if (s.meta["prompt_version"], s.meta["pin_sha256"]) != (pin or running_pin(extract_model, audit_model)):
        return _mark(s, "frozen", "prompts, loop, runner, models or scrubber changed since take-up")
    _tidy(s)
    try:
        # One handle: its first bytes and its own cwd are verified, then the
        # same file is read. Another file under the name (a different head, or
        # another project's cwd past the head) is blocked before any is read.
        with open(s.meta["transcript"], "rb") as f:
            why = _foreign(s.meta, f)
            if why:
                return _mark(s, "blocked", why)
            pairs, final = source.checkpoints(f, s.cursor())
    except source.TranscriptChanged:
        # Nothing is retired: what was committed stays as it was.
        return _mark(s, "changed", "the transcript's consumed bytes changed")
    except OSError:
        return Outcome("failed", "unreadable")
    if not pairs:
        if final.offset != s.meta["cursor"]["offset"]:     # trailing records: never read twice
            try:
                _save(s, dict(s.meta, cursor=_cursor(final)))
            except OSError:
                return Outcome("failed", "io")
        return Outcome("idle")
    if not budget.can_start():
        return Outcome("failed", "budget") if budget.fault else Outcome("exhausted")
    summary, checkpoint = pairs[0]
    n, text, calls = s.meta["steps"] + 1, scrub_secrets(summary.text), []
    log = None
    if attempts is not None:
        def log(line):
            attempts({"session": s.meta["session"], "summary": summary.uuid, "n": n, **line})
    try:
        state, report = run_step(s.state, text, n, call, calls.append, extract_model, audit_model, budget.reserve,
                                 log)
    except OSError:                         # the attempt log refused the reservation line: no call made
        return Outcome("failed", "io", n)
    except Exhausted:
        return Outcome("failed", "budget", n) if budget.fault else Outcome("exhausted", summary=n)
    except Cancelled:
        return Outcome("cancelled", summary=n)
    except CallFailed as e:
        return Outcome("failed", e.category, n)
    try:
        _commit(s, n, summary, text, state, report, calls, checkpoint, budget.today().isoformat())
    except OSError:
        return Outcome("failed", "io", n)
    return Outcome("step", summary=n, report=report)
