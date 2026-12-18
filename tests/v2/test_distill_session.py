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


def new(tmp_path, texts=TEXTS, limit=100):
    tmp_path.mkdir(parents=True, exist_ok=True)
    t = transcript(tmp_path / "t.jsonl", texts)
    root = tmp_path / "sessions"
    s = session.create(root, SID, "alpha", t, cwd=CWD)
    return root, t, s, budget_mod.Budget(tmp_path / "budget.json", limit, clock=Clock())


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
    assert "correct-horse" not in (s.dir / "summaries" / "summary-01.md").read_text(encoding="utf-8")
    assert json.loads((s.dir / "session.json").read_text(encoding="utf-8"))["steps_on_date"] == 3


def committed(s: session.Session) -> dict:
    """Everything a scorer reads, minus the byte lengths of the logs (a retried
    call leaves its failed attempt in calls.jsonl, which is information, not
    state) and the transcript's path, which differs between test cases."""
    meta = json.loads((s.dir / "session.json").read_text(encoding="utf-8"))
    meta.pop("logs"), meta.pop("transcript")
    return {"meta": meta,
            "state": (s.run / "state.json").read_text(encoding="utf-8"),
            "named": (s.run / meta["state"]).read_text(encoding="utf-8"),
            "states": sorted(p.name for p in s.run.glob("state-*.json")),
            "steps": (s.run / "steps.jsonl").read_text(encoding="utf-8"),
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
    assert mine["steps"] == (r / "run-1" / "steps.jsonl").read_text(encoding="utf-8")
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
    """apply_next until idle; a crash is a restart: memory gone, disk kept."""
    s = session.load(root, SID, "alpha", t)
    for _ in range(limit):
        try:
            if session.apply_next(s, model, b).kind == "idle":
                return s
        except Crash:
            s = session.load(root, SID, "alpha", t)
            assert not s.blocked, s.blocked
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
    again = session.load(root, SID, "alpha", t)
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
    assert session.load(root, SID, "alpha", t).status == "frozen"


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


@pytest.mark.parametrize("damage", [corrupt_json, edit(schema=2), edit(session=OTHER), edit(steps=2),
                                    edit(status="paused"), edit(steps=True), edit(state="state-09.json"),
                                    edit(cursor={"offset": 1, "head": "", "tail": "", "seen": []}),
                                    edit(project="beta"), edit(transcript="C:/elsewhere/t.jsonl"),
                                    remove("state-01.json"), shorten])
def test_a_damaged_record_is_blocked_kept_and_never_reinitialised(tmp_path, damage):
    root, t, s, b = new(tmp_path)
    session.apply_next(s, Model(), b)
    damage(s)
    kept = (s.dir / "session.json").read_bytes()
    loaded = session.load(root, SID, "alpha", t)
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
    assert session.load(root, SID, "alpha", t).status == "blocked"
    assert session.apply_next(session.load(root, OTHER, "alpha", tmp_path / "t2.jsonl"), Model(), b).kind == "step"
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
    o = session.apply_next(s, model, budget_mod.Budget(tmp_path / "budget.json", 100, clock=Clock()))
    assert (o.kind, o.category, model.attempts) == ("blocked", "transcript cwd differs", [])


def test_a_record_bound_to_another_project_path_is_blocked(tmp_path):
    root, t, s, b = new(tmp_path)
    assert session.bind(s, "alpha", t, CWD) is None
    assert session.bind(s, "alpha", t, "C:/work/elsewhere").kind == "blocked"
    assert session.load(root, SID, "alpha", t).meta["reason"] == "bound to another project path"


def test_a_new_session_records_what_it_is_bound_to(tmp_path):
    root, t, s, b = new(tmp_path)
    meta = json.loads((s.dir / "session.json").read_text(encoding="utf-8"))
    assert meta["schema"] == 1 and meta["session"] == SID and meta["project"] == "alpha"
    assert meta["identity"]["size_at_takeup"] == t.stat().st_size and meta["identity"]["head"]
    assert (meta["prompt_version"], meta["loop_sha256"]) == session.running_pin()
    assert (meta["status"], meta["steps"], meta["cursor"]["offset"]) == ("active", 0, 0)
    assert sorted(p.name for p in root.iterdir()) == [SID]
