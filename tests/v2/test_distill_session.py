"""One session's distillation on disk: one summary per step, committed by a
single atomic write, so a crash anywhere re-runs at most that summary and the
committed record ends exactly as an uninterrupted run's."""
import json
from datetime import date
from pathlib import Path

import pytest

from mainframe.distill import budget as budget_mod
from mainframe.distill import replay, session, source

SID = "0f8e2c1a-1b2c-4d3e-8f40-5a6b7c8d9e01"
OTHER = "0f8e2c1a-1b2c-4d3e-8f40-5a6b7c8d9e02"
TEXTS = ["- The watcher debounces for two seconds.\n- password: correct-horse-battery",
         "- The index rebuilds when the model path changes.",
         "- Captures are immutable once written.\n- RETIRE: the watcher no longer debounces at all."]
CWD = "C:/work/alpha"                 # synthetic: a cwd is compared as text, never opened


def rec(**fields):
    return json.dumps(fields, separators=(",", ":"))


def summary(i, text):
    return rec(type="user", isCompactSummary=True, uuid=f"u{i}", timestamp=f"2026-12-17T10:00:0{i}Z",
               message={"content": text})


def transcript(path: Path, texts=TEXTS, cwd=None):
    # The first record fills the 4 KiB identity window, as a real session's
    # opening records do: a change past it is `changed`, not another file.
    lines = [rec(type="permission-mode", mode="default", pad="p" * source._EDGE),
             rec(type="user", cwd=cwd or CWD, uuid="c0", message={"content": "hi"})]
    for i, t in enumerate(texts, 1):
        lines += [summary(i, t), rec(type="assistant", uuid=f"x{i}", message={"content": "ok"})]
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return path


class Model:
    """Fake `claude_call`: extract adds the summary's first bullet, and retires
    A001 when the summary says RETIRE; audit changes nothing. Counts attempts."""
    def __init__(self, fail=None):
        self.attempts, self.prompts, self.fail = [], [], fail

    def __call__(self, model, prompt, **kw):
        self.attempts.append(model)
        self.prompts.append(prompt)
        if self.fail and self.fail(model, prompt):
            return {"ok": False, "text": "", "cost_usd": 0.0, "error": self.fail(model, prompt)}
        text = prompt.rsplit("SUMMARY:\n", 1)[1]
        reply = {}
        if model == "haiku":
            first = text.splitlines()[0][2:]
            reply = {"add": [{"kind": "note", "status": "settled", "title": "t", "statement": first,
                              "evidence": first}]}
            retire = [line[2:] for line in text.splitlines() if "RETIRE" in line]
            if retire and '"id": "A001"' in prompt.split("PENDING:", 1)[0]:
                reply["retire"] = [{"id": "A001", "because": retire[0]}]
        return {"ok": True, "text": json.dumps(reply), "cost_usd": 0.01, "error": ""}


class Clock:
    def __init__(self):
        self.day = date(2026, 12, 17)

    def __call__(self):
        return self.day


def budget(path, limit=100):
    b = budget_mod.Budget(path, limit, clock=Clock())
    b.create()                                          # as the worker does for a new distill directory
    return b


def new(tmp_path, texts=TEXTS, limit=100):
    tmp_path.mkdir(parents=True, exist_ok=True)
    t = transcript(tmp_path / "t.jsonl", texts)
    root = tmp_path / "sessions"
    s = session.create(root, SID, "alpha", t, cwd=CWD)
    return root, t, s, budget(tmp_path / "budget.json", limit)


def lines(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def until_idle(s, model, b, limit=20):
    kinds = []
    for _ in range(limit):
        o = session.apply_next(s, model, b)
        kinds.append(o.kind)
        if o.kind == "idle":
            return kinds
    raise AssertionError(kinds)


def test_one_summary_per_step_each_committed_with_its_checkpoint(tmp_path):
    root, t, s, b = new(tmp_path)
    pairs, final = source.checkpoints(t)
    model = Model()
    for n in (1, 2, 3):
        o = session.apply_next(s, model, b)
        assert (o.kind, o.summary) == ("step", n)
        meta = json.loads((s.dir / "session.json").read_text(encoding="utf-8"))
        assert meta["steps"] == n and meta["state"] == f"state-{n:02d}.json"
        assert meta["cursor"]["offset"] == pairs[n - 1][1].offset
        assert sorted(p.name for p in s.run.glob("state-*.json")) == [f"state-{n:02d}.json"]
        assert [x["summary"] for x in lines(s.run / "steps.jsonl")] == list(range(1, n + 1))
    assert session.apply_next(s, model, b).kind == "idle"
    assert json.loads((s.dir / "session.json").read_text(encoding="utf-8"))["cursor"]["offset"] == final.offset
    assert len(model.attempts) == 6 and b.remaining() == 94
    assert "correct-horse" not in (s.dir / "summaries" / "summary-001.md").read_text(encoding="utf-8")
    assert json.loads((s.dir / "session.json").read_text(encoding="utf-8"))["steps_on_date"] == 3


def committed(s: session.Session) -> dict:
    """Everything a scorer reads, minus the byte lengths of the logs (a retried
    call leaves its failed attempt in calls.jsonl, which is information, not
    state), the transcript's path, which differs between test cases, and the
    wall-clock times, which differ between runs."""
    meta = json.loads((s.dir / "session.json").read_text(encoding="utf-8"))
    meta.pop("logs"), meta.pop("transcript")
    assert meta.pop("taken_up_at")
    return {"meta": meta,
            "state": (s.run / "state.json").read_text(encoding="utf-8"),
            "named": (s.run / meta["state"]).read_text(encoding="utf-8"),
            "states": sorted(p.name for p in s.run.glob("state-*.json")),
            "steps": [{k: v for k, v in x.items() if k != "committed_at"} for x in lines(s.run / "steps.jsonl")],
            "replies": [c for c in lines(s.run / "calls.jsonl") if c["ok"]],
            "summaries": {p.name: p.read_bytes() for p in (s.dir / "summaries").iterdir()}}


def test_a_session_ends_exactly_as_replay_of_the_same_transcript(tmp_path):
    """Shadow output is read by the gate's tools: the same layout, the same bytes."""
    root, t, s, b = new(tmp_path)
    until_idle(s, Model(), b)
    replay.replay([t], tmp_path / "out", call=Model())
    r = tmp_path / "out" / "t"
    mine = committed(s)
    assert mine["state"] == (r / "run-1" / "state.json").read_text(encoding="utf-8")
    assert mine["steps"] == lines(r / "run-1" / "steps.jsonl")          # committed_at aside
    assert all(x["committed_at"] for x in lines(s.run / "steps.jsonl"))
    assert mine["replies"] == lines(r / "run-1" / "calls.jsonl")
    assert mine["summaries"] == {p.name: p.read_bytes() for p in (r / "summaries").iterdir()}
    assert len(json.loads(mine["state"])["retired"]) == 1


class Crash(BaseException):
    """The process dies here: not an error anything may catch."""


class Faults:
    """Every boundary the step crosses: the transcript read, each reservation,
    each call, each truncate, append and file write. The k-th one fails as
    `mode`: a crash, an OSError (a failed call for a call), or, for an append,
    a torn line and then a crash."""
    def __init__(self, monkeypatch, k, mode):
        self.k, self.mode, self.names = k, mode, []
        for mod, name in ((session, "write_atomic"), (session, "_append"), (session, "_truncate"),
                          (source, "checkpoints"), (budget_mod, "write_atomic")):
            monkeypatch.setattr(mod, name, self._wrap(getattr(mod, name), f"{mod.__name__}.{name}"))

    def hit(self, name) -> bool:
        self.names.append(name)
        return len(self.names) == self.k

    def _wrap(self, real, name):
        def boundary(*a, **kw):
            if self.hit(name):
                if self.mode == "torn":
                    with open(a[0], "ab") as f:
                        f.write(b'{"summary": 9, "pa')
                if self.mode == "oserror":
                    raise OSError(5, "injected")
                raise Crash(name)
            return real(*a, **kw)
        return boundary

    def model(self, inner):
        def call(m, prompt, **kw):
            if self.hit("call"):
                if self.mode == "oserror":
                    inner.attempts.append(m)
                    return {"ok": False, "text": "", "cost_usd": 0.0, "error": "exit 1: injected"}
                raise Crash("call")
            return inner(m, prompt, **kw)
        return call


def run_restarting(root, t, model, b, limit=40):
    """apply_next until idle; a crash is a restart: memory gone, disk kept.
    Load tidies, so it crosses boundaries too, and can itself crash."""
    s = None
    for _ in range(limit):
        try:
            if s is None:
                s = session.recover(root, SID)
                assert not s.blocked, s.blocked
            if session.apply_next(s, model, b).kind == "idle":
                return s
        except Crash:
            s = None
    raise AssertionError("never idle")


def test_a_failure_at_any_boundary_ends_as_an_uninterrupted_run(tmp_path, monkeypatch):
    texts = [TEXTS[0], TEXTS[2]]                      # two steps, the second retiring: kept small, file ops are slow
    _, _, ref, ref_budget = new(tmp_path / "ref", texts)
    counter = Faults(monkeypatch, 0, "crash")
    until_idle(ref, counter.model(Model()), ref_budget)
    want, names = committed(ref), counter.names
    monkeypatch.undo()
    assert len(json.loads(want["state"])["retired"]) == 1
    assert {n.rsplit(".", 1)[-1] for n in names} == {"call", "write_atomic", "_append", "_truncate", "checkpoints"}
    cases = [(mode, k) for mode in ("crash", "oserror") for k in range(1, len(names) + 1)]
    cases += [("torn", k) for k, name in enumerate(names, 1) if name.endswith("_append")]
    for mode, k in cases:
        case = tmp_path / f"{mode}-{k}"
        root, t, _, b = new(case, texts)
        model = Model()
        with monkeypatch.context() as mp:
            faults = Faults(mp, k, mode)
            s = run_restarting(root, t, faults.model(model), b)
        got = committed(s)
        assert got == want, (mode, k, names[k - 1])
        assert len(model.attempts) <= json.loads((case / "budget.json").read_text())["calls"], (mode, k)
        assert got["meta"]["cursor"]["seen"] == ["u1", "u2"]
        for n in (1, 2):                              # exactly one reply per pass: rebuild.py's own check
            assert [(c["summary"], c["pass"]) for c in got["replies"] if c["summary"] == n] == \
                [(n, "extract"), (n, "audit")], (mode, k)
        gate_check(session.export(root, SID, case / "export"))


def test_a_transcript_replaced_past_the_checkpoint_marks_the_session_changed(tmp_path):
    root, t, s, b = new(tmp_path)
    model = Model()
    session.apply_next(s, model, b), session.apply_next(s, model, b)
    before = committed(s)
    transcript(t, ["- Another session entirely, with a longer first summary.", *TEXTS])
    o = session.apply_next(s, model, b)
    assert o.kind == "changed" and len(model.attempts) == 4
    after = committed(s)
    assert after["meta"]["status"] == "changed" and after["meta"]["reason"]
    after["meta"].update(status="active", reason="")
    assert after == before                            # nothing retired, nothing lost
    again = session.load(root, SID)
    assert session.apply_next(again, model, b).kind == "changed" and len(model.attempts) == 4


def test_a_transcript_truncated_after_the_last_summary_is_changed_too(tmp_path):
    root, t, s, b = new(tmp_path)
    until_idle(s, Model(), b)
    t.write_bytes(t.read_bytes()[:-10])
    assert session.apply_next(s, Model(), b).kind == "changed"


def test_appended_records_are_read_on_the_next_step(tmp_path):
    root, t, s, b = new(tmp_path, texts=TEXTS[:1])
    model = Model()
    assert until_idle(s, model, b) == ["step", "idle"]
    with t.open("ab") as f:
        f.write((summary(2, TEXTS[1]) + "\n").encode("utf-8"))
    assert until_idle(s, model, b) == ["step", "idle"]
    assert s.meta["steps"] == 2


def test_no_step_starts_without_two_calls_and_exhaustion_is_not_a_failure(tmp_path):
    root, t, s, b = new(tmp_path, limit=4)
    model = Model(fail=lambda m, p: "exit 1: boom" if m == "haiku" and len(model.attempts) == 1 else None)
    assert session.apply_next(s, model, b).kind == "step"          # extract retried: 3 calls
    o = session.apply_next(s, model, b)
    assert (o.kind, o.category) == ("exhausted", "") and len(model.attempts) == 3
    assert s.meta["steps"] == 1


def test_a_budget_spent_mid_step_commits_nothing_and_the_step_reruns(tmp_path):
    root, t, s, b = new(tmp_path, limit=4)
    b.reserve(), b.reserve()
    model = Model(fail=lambda m, p: "exit 1: boom" if len(model.attempts) == 1 else None)
    o = session.apply_next(s, model, b)
    assert (o.kind, o.summary) == ("exhausted", 1) and len(model.attempts) == 2
    assert s.meta["steps"] == 0 and lines(s.run / "calls.jsonl") == []
    b.today.day = date(2026, 12, 18)
    assert session.apply_next(s, model, b).kind == "step"


def test_an_unreadable_budget_is_a_failure_not_exhaustion(tmp_path):
    root, t, s, b = new(tmp_path)
    (tmp_path / "budget.json").write_text("{", encoding="utf-8")
    model = Model()
    assert (session.apply_next(s, model, b).kind, model.attempts) == ("failed", [])


def test_a_cancelled_call_is_never_retried(tmp_path):
    root, t, s, b = new(tmp_path)
    model = Model(fail=lambda m, p: "cancelled")
    assert session.apply_next(s, model, b).kind == "cancelled" and len(model.attempts) == 1
    assert s.meta["steps"] == 0


def test_a_call_failing_twice_fails_the_step_and_commits_nothing(tmp_path):
    root, t, s, b = new(tmp_path)
    model = Model(fail=lambda m, p: "exit 1: boom" if m == "sonnet" else None)
    o = session.apply_next(s, model, b)
    assert (o.kind, o.category, o.summary) == ("failed", "call", 1) and model.attempts == ["haiku", "sonnet", "sonnet"]
    assert s.meta["steps"] == 0 and not (s.run / "steps.jsonl").exists()


def test_a_session_pinned_to_other_prompts_is_frozen_not_continued(tmp_path):
    root, t, s, b = new(tmp_path)
    model = Model()
    session.apply_next(s, model, b)
    o = session.apply_next(s, model, b, pin=("0.0", "f" * 64))
    assert o.kind == "frozen" and len(model.attempts) == 2
    assert session.load(root, SID).status == "frozen"


def corrupt_json(s):
    (s.dir / "session.json").write_text("{", encoding="utf-8")


def edit(**fields):
    def apply(s):
        meta = json.loads((s.dir / "session.json").read_text(encoding="utf-8"))
        meta.update(fields)
        (s.dir / "session.json").write_text(json.dumps(meta), encoding="utf-8")
    return apply


def remove(name):
    return lambda s: (s.run / name).unlink()


def shorten(s):
    (s.run / "calls.jsonl").write_bytes((s.run / "calls.jsonl").read_bytes()[:-5])


def log_length(log, delta=None, to=None):
    """A committed length moved: a 0 would let the next commit cut the history."""
    def apply(s):
        meta = json.loads((s.dir / "session.json").read_text(encoding="utf-8"))
        meta["logs"][log] = to if to is not None else meta["logs"][log] + delta
        (s.dir / "session.json").write_text(json.dumps(meta), encoding="utf-8")
    return apply


def same_length(name, old: bytes, new: bytes):
    def apply(s):
        body = (s.run / name).read_bytes()
        assert old in body and len(old) == len(new)
        (s.run / name).write_bytes(body.replace(old, new, 1))
    return apply


def deep(name):
    """Nested past the parser's depth: json raises RecursionError, not ValueError."""
    def apply(s):
        path = s.dir / name if name == "session.json" else s.run / name
        path.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
    return apply


def state_value(**fields):
    def apply(s):
        state = json.loads((s.run / "state-01.json").read_text(encoding="utf-8"))
        state.update(fields)
        (s.run / "state-01.json").write_text(json.dumps(state), encoding="utf-8")
    return apply


@pytest.mark.parametrize("damage", [corrupt_json, edit(schema=2), edit(session=OTHER), edit(steps=2),
                                    edit(status="paused"), edit(steps=True), edit(state="state-09.json"),
                                    edit(cursor={"offset": 1, "head": "", "tail": "", "seen": []}),
                                    remove("state-01.json"), shorten,
                                    log_length("calls", to=0), log_length("steps", to=0),
                                    log_length("calls", delta=-3), log_length("steps", delta=-1),
                                    same_length("steps.jsonl", b'"summary": 1', b'"summary": 7'),
                                    same_length("calls.jsonl", b'{"summary"', b'["summary"'),
                                    same_length("calls.jsonl", b'"pass": "audit"', b'"pass": "xudit"'),
                                    same_length("calls.jsonl", b'"pass": "audit"', b'"pass": ["aud"]'),
                                    same_length("calls.jsonl", b'"ok": true', b'"ok": [{}]'),
                                    deep("session.json"), deep("state-01.json"),
                                    state_value(accepted=None), state_value(pending=[]),
                                    state_value(seq={"A": "1", "P": 0}), state_value(retired={}),
                                    state_value(accepted={"A001": "text"}),
                                    edit(steps_on_date="1"), edit(admission="1"), edit(taken_up_at=None),
                                    edit(cwd=None)])
def test_a_damaged_record_is_blocked_kept_and_never_reinitialised(tmp_path, damage):
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b)
    damage(s)
    kept = (s.dir / "session.json").read_bytes()
    loaded = session.load(root, SID)
    assert loaded.status == "blocked" and loaded.blocked
    model = Model()
    assert session.apply_next(loaded, model, b).kind == "blocked" and model.attempts == []
    assert (s.dir / "session.json").read_bytes() == kept
    with pytest.raises(FileExistsError):
        session.create(root, SID, "alpha", t, cwd=CWD)


def test_one_blocked_session_leaves_the_others_running(tmp_path):
    root, t, s, b = new(tmp_path)
    other = session.create(root, OTHER, "alpha", transcript(tmp_path / "t2.jsonl"), cwd=CWD)
    corrupt_json(s)
    assert session.load(root, SID).status == "blocked"
    assert session.apply_next(session.load(root, OTHER), Model(), b).kind == "step"
    assert other.dir.is_dir()


@pytest.mark.parametrize("bad", ["not-a-uuid", "../" + SID, SID.upper(), SID + ".tmp", ""])
def test_session_ids_must_be_uuid_shaped(tmp_path, bad):
    t = transcript(tmp_path / "t.jsonl")
    with pytest.raises(ValueError):
        session.create(tmp_path / "sessions", bad, "alpha", t, cwd=CWD)
    assert session.load(tmp_path / "sessions", bad).status == "blocked"


def test_scan_reports_anything_but_sessions(tmp_path):
    root, t, s, b = new(tmp_path)
    (root / "notes.txt").write_text("x", encoding="utf-8")
    (root / OTHER.upper()).mkdir()
    assert session.scan(root) == ([SID], [OTHER.upper(), "notes.txt"])
    assert session.scan(tmp_path / "none") == ([], [])


# --- recovery at load, and the committed-only export -------------------------

def crash_at_commit(monkeypatch, at_step):
    """The process dies writing session.json for step `at_step`: after its
    summary, state and log lines are on disk, before the commit."""
    real, seen = session.write_atomic, []

    def write(path, text):
        if Path(path).name == "session.json" and '"steps": %d,' % at_step in text:
            seen.append(path)
            raise Crash("commit")
        return real(path, text)
    monkeypatch.setattr(session, "write_atomic", write)
    return seen


def test_summary_names_sort_in_summary_order(tmp_path):
    s = source.Summary("u", "t", "x")
    for n in (2, 11, 100):
        session.write_summary(tmp_path, n, s, "text")
    assert [p.name for p in sorted(tmp_path.glob("summary-*.md"))] == \
        ["summary-002.md", "summary-011.md", "summary-100.md"]


def test_recover_cuts_what_an_uncommitted_step_left(tmp_path, monkeypatch):
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b)
    want = {p: (s.run / p).read_bytes() for p in ("calls.jsonl", "steps.jsonl", "state.json")}
    with monkeypatch.context() as mp:
        assert crash_at_commit(mp, 2) is not None
        with pytest.raises(Crash):
            session.apply_next(s, Model(), b)
    assert len(list((s.dir / "summaries").iterdir())) == 2          # the crash left step 2's files
    loaded = session.recover(root, SID)
    assert not loaded.blocked and loaded.meta["steps"] == 1
    assert {p: (s.run / p).read_bytes() for p in want} == want
    assert sorted(p.name for p in (s.dir / "summaries").iterdir()) == ["summary-001.md"]
    assert sorted(p.name for p in s.run.glob("state-*.json")) == ["state-01.json"]


def gate_check(d: Path) -> dict:
    """The gate's rebuild.py and metrics.py checks, re-implemented: the
    summaries, the step lines and the good reply pairs agree in number, and
    replaying the recorded replies through loop.step reproduces state.json."""
    from mainframe.distill import loop
    texts = [p.read_text(encoding="utf-8").split("\n", 1)[1] for p in sorted((d / "summaries").glob("summary-*.md"))]
    run = d / "run-1"
    replies = {}
    for c in lines(run / "calls.jsonl"):
        if c["ok"]:
            replies.setdefault((c["summary"], c["pass"]), []).append(c["reply"])
    steps = len(lines(run / "steps.jsonl"))
    assert len(texts) == steps == len(replies) // 2 and len(replies) % 2 == 0
    state = loop.new_state()
    for n in range(1, steps + 1):
        ex, au = replies[(n, "extract")], replies[(n, "audit")]
        assert len(ex) == 1 and len(au) == 1, (n, ex, au)
        state, _ = loop.step(state, texts[n - 1], n, lambda _p, r=ex[0]: r, lambda _p, r=au[0]: r)
    saved = json.loads((run / "state.json").read_text(encoding="utf-8"))
    assert json.dumps(saved, sort_keys=True) == json.dumps(state, sort_keys=True)
    return state


def test_a_step_interrupted_before_its_commit_exports_only_what_was_committed(tmp_path, monkeypatch):
    """The reviewer's case: step 3 dies after its log writes and before the
    commit, and no model call is ever made again (the session is then frozen,
    say). The export is what the gate scores."""
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b), session.apply_next(s, Model(), b)
    with monkeypatch.context() as mp:
        crash_at_commit(mp, 3)
        with pytest.raises(Crash):
            session.apply_next(s, Model(), b)

    def no_call(*a, **kw):
        raise AssertionError("no model call after the crash")
    loaded = session.load(root, SID)
    assert session.apply_next(loaded, no_call, b, pin=("0.0", "f" * 64)).kind == "frozen"
    out = session.export(root, SID, tmp_path / "export")
    assert out == tmp_path / "export" / SID
    state = gate_check(out)
    assert len(state["accepted"]) == 2 and json.loads((out / "session.json").read_text("utf-8"))["steps"] == 2


def test_export_reads_only_the_committed_prefix_and_never_writes(tmp_path, monkeypatch):
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b)
    with monkeypatch.context() as mp:
        crash_at_commit(mp, 2)
        with pytest.raises(Crash):
            session.apply_next(s, Model(), b)
    before = {p: p.read_bytes() for p in s.dir.rglob("*") if p.is_file()}
    out = session.export(root, SID, tmp_path / "export")
    assert {p: p.read_bytes() for p in s.dir.rglob("*") if p.is_file()} == before     # the record as found
    assert sorted(p.name for p in (out / "summaries").iterdir()) == ["summary-001.md"]
    assert [x["summary"] for x in lines(out / "run-1" / "steps.jsonl")] == [1]
    assert {x["summary"] for x in lines(out / "run-1" / "calls.jsonl")} == {1}
    gate_check(out)


@pytest.mark.parametrize("where", ["exists", "in_git", "blocked"])
def test_export_refuses(tmp_path, where):
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b)
    out = tmp_path / "out"
    if where == "exists":
        out.mkdir()
    elif where == "in_git":
        (tmp_path / "repo" / ".git").mkdir(parents=True)
        out = tmp_path / "repo" / "out"
    else:
        corrupt_json(s)
    with pytest.raises(ValueError):
        session.export(root, SID, out)


def test_the_cli_exports_a_session(tmp_path, capsys):
    from mainframe.adapters import cli
    mainframe_dir = tmp_path / "mf"
    t = transcript(tmp_path / "t.jsonl")
    s = session.create(mainframe_dir / "distill" / "sessions", SID, "alpha", t, cwd=CWD)
    session.apply_next(s, Model(), budget(tmp_path / "budget.json"))
    config = {"paths": {"mainframe_dir": str(mainframe_dir)}}
    assert cli.main(["distill", "export", SID, "--out", str(tmp_path / "x")], config=config) == 0
    gate_check(tmp_path / "x" / SID)
    assert cli.main(["distill", "export", SID, "--out", str(tmp_path / "x")], config=config) == 1
    assert "refused" in capsys.readouterr().err


def test_a_transcript_of_another_cwd_is_never_taken_up(tmp_path):
    t = transcript(tmp_path / "t.jsonl", cwd="C:/work/beta")
    with pytest.raises(session.NotOwned):
        session.create(tmp_path / "sessions", SID, "alpha", t, cwd=CWD)
    assert not (tmp_path / "sessions" / SID).exists()


def test_a_cwd_changed_past_the_head_blocks_before_anything_is_read(tmp_path):
    """The head is the first 4 KiB; a cwd recorded past it is checked on its own."""
    def padded(cwd):
        lines = [rec(type="permission-mode", mode="x" * 5000), rec(type="user", cwd=cwd, uuid="c0"),
                 summary(1, TEXTS[0])]
        (tmp_path / "t.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        return tmp_path / "t.jsonl"
    t = padded(CWD)
    s = session.create(tmp_path / "sessions", SID, "alpha", t, cwd=CWD)
    padded("C:/work/beta")
    model = Model()
    o = session.apply_next(s, model, budget(tmp_path / "budget.json"))
    assert (o.kind, o.category, model.attempts) == ("blocked", "transcript cwd differs", [])


@pytest.mark.parametrize("found, why", [({"project": "beta"}, "bound to another project"),
                                        ({"transcript": "C:/elsewhere/t.jsonl"}, "bound to another transcript"),
                                        ({"cwd": "C:/work/elsewhere"}, "bound to another project path")])
def test_a_record_bound_to_something_else_is_blocked(tmp_path, found, why):
    root, t, s, b = new(tmp_path)
    own = {"project": "alpha", "transcript": t, "cwd": CWD}
    assert session.bind(s, **own) is None
    assert session.bind(s, **dict(own, **found)).kind == "blocked"
    assert session.load(root, SID).meta["reason"] == why


def test_the_pin_covers_the_runner_the_models_and_the_scrubber(tmp_path, monkeypatch):
    """A session is continued only by the code that started it: the loop, and
    also the child's prompt and isolation, the models and the scrubber."""
    from mainframe.core import secrets
    from mainframe.distill import runner
    base = session.running_pin()
    assert session.running_pin() == base and session.running_pin("haiku", "opus") != base
    with monkeypatch.context() as mp:
        mp.setattr(runner, "isolated_args", lambda model: ["-p", "--model", model])
        assert session.running_pin() != base
    with monkeypatch.context() as mp:
        mp.setattr(runner, "SYSTEM", "another system prompt")
        assert session.running_pin() != base
    other = tmp_path / "secrets.py"
    other.write_text("# another scrubber\n", encoding="utf-8")
    monkeypatch.setattr(secrets, "__file__", str(other))
    assert session.running_pin() != base


def test_a_new_session_records_what_it_is_bound_to(tmp_path):
    root, t, s, b = new(tmp_path)
    meta = json.loads((s.dir / "session.json").read_text(encoding="utf-8"))
    assert meta["schema"] == 1 and meta["session"] == SID and meta["project"] == "alpha"
    assert meta["identity"]["size_at_takeup"] == t.stat().st_size and meta["identity"]["head"]
    assert (meta["prompt_version"], meta["pin_sha256"]) == session.running_pin()
    assert meta["admission"] == 0 and meta["taken_up_at"].endswith("+00:00")
    assert (meta["status"], meta["steps"], meta["cursor"]["offset"]) == ("active", 0, 0)
    assert sorted(p.name for p in root.iterdir()) == [SID]


def test_load_never_writes_and_recover_cuts_what_an_uncommitted_step_left(tmp_path, monkeypatch):
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b)
    with monkeypatch.context() as mp:
        crash_at_commit(mp, 2)
        with pytest.raises(Crash):
            session.apply_next(s, Model(), b)
    before = {p: p.read_bytes() for p in s.dir.rglob("*") if p.is_file()}
    loaded = session.load(root, SID)
    assert not loaded.blocked and loaded.meta["steps"] == 1
    assert {p: p.read_bytes() for p in s.dir.rglob("*") if p.is_file()} == before
    recovered = session.recover(root, SID)
    assert not recovered.blocked and sorted(p.name for p in (s.dir / "summaries").iterdir()) == ["summary-001.md"]


def test_every_committed_summary_must_exist_not_only_the_latest(tmp_path):
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b), session.apply_next(s, Model(), b)
    (s.dir / "summaries" / "summary-001.md").unlink()
    assert session.load(root, SID).blocked == "summary missing"
    assert session.recover(root, SID).blocked == "summary missing"


def test_export_until_keeps_the_steps_committed_by_then_and_rebuilds_their_state(tmp_path, monkeypatch, capsys):
    from datetime import datetime, timezone
    from mainframe.adapters import cli
    clock = {"t": "2026-12-17T10:00:00.000+00:00"}
    monkeypatch.setattr(session, "_now", lambda: clock["t"])
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b), session.apply_next(s, Model(), b)
    at_two = (s.run / "state.json").read_bytes()
    clock["t"] = "2026-12-18T10:00:00.000+00:00"
    session.apply_next(s, Model(), b)
    cut = session.export(root, SID, tmp_path / "x", until=datetime(2026, 12, 17, 23, 59, 59, tzinfo=timezone.utc))
    gate_check(cut)
    assert (cut / "run-1" / "state.json").read_bytes() == at_two
    assert sorted(p.name for p in (cut / "summaries").iterdir()) == ["summary-001.md", "summary-002.md"]
    assert {c["summary"] for c in lines(cut / "run-1" / "calls.jsonl")} == {1, 2}
    meta = json.loads((cut / "session.json").read_text("utf-8"))
    assert meta["steps"] == 2 and meta["export_until"].startswith("2026-12-17T23:59:59")
    whole = session.export(root, SID, tmp_path / "y", until=datetime(2026, 12, 19, tzinfo=timezone.utc))
    assert (whole / "run-1" / "state.json").read_bytes() == (s.run / "state.json").read_bytes()
    gate_check(session.export(root, SID, tmp_path / "z", until=datetime(2026, 12, 1, tzinfo=timezone.utc)))
    config = {"paths": {"mainframe_dir": str(tmp_path)}}
    (tmp_path / "distill").mkdir()
    root.rename(tmp_path / "distill" / "sessions")
    assert cli.main(["distill", "export", SID, "--out", str(tmp_path / "c"), "--until",
                     "2026-12-17T23:59:59Z"], config=config) == 0
    assert (tmp_path / "c" / SID / "run-1" / "state.json").read_bytes() == at_two
    assert cli.main(["distill", "export", SID, "--out", str(tmp_path / "d"), "--until",
                     "2026-12-17T23:59:59"], config=config) == 1                  # no zone: refused
    assert "UTC" in capsys.readouterr().err


def test_export_until_refuses_replies_that_do_not_rebuild_the_committed_state(tmp_path):
    from datetime import datetime, timezone
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b)
    state = json.loads((s.run / "state-01.json").read_text("utf-8"))
    state["accepted"]["A001"]["statement"] = "not what the replies say"
    (s.run / "state-01.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    with pytest.raises(ValueError):
        session.export(root, SID, tmp_path / "x", until=datetime(2030, 1, 1, tzinfo=timezone.utc))
