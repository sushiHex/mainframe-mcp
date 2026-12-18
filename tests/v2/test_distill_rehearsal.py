"""An offline rehearsal of the shadow distiller: 14 simulated days with fake
calls and an injected clock. Three projects, a restart every day, a budget
spent and polled several times a day, and one of each fault the worker must
survive: a malformed ledger, an attempt line torn by a crash, a session id
found twice, a child that cannot start. What must hold throughout: no call
ever reads an excluded or foreign transcript, never two children at once,
every reserved call is in the ledger, every eligible session advances, and
the day-14 export rebuilds under the gate's check."""
import json
import shutil
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from mainframe.distill import session, source
from mainframe.memory.lanes import Lanes
from mainframe.service.distiller import Distiller
from mainframe.service.events import EventStore
from v2.test_distill_session import Crash, Model, gate_check, rec

DAYS, ROUNDS, LIMIT = 14, 6, 6                       # six calls a day: three steps, then polling a spent day
FORBIDDEN = ("SECRETPROJ", "FOREIGNCWD", "OTHERPROJ", "OLDMARK", "DUPCOPY")


def sid(n: int) -> str:
    return f"0f8e2c1a-1b2c-4d3e-8f40-5a6b7c8d{n:04d}"


class Sim:
    """The injected clock: the budget's local day, and every UTC time the
    records carry (taken up, reserved, committed), one second apart."""
    def __init__(self):
        self.day, self.sec = date(2026, 12, 1), 0

    def __call__(self):
        return self.day

    def now(self) -> str:
        self.sec += 1
        assert self.sec < 86400
        return f"{self.day.isoformat()}T{self.sec // 3600:02d}:{self.sec // 60 % 60:02d}:{self.sec % 60:02d}.000+00:00"

    def next_day(self):
        self.day, self.sec = self.day + timedelta(days=1), 0


class Calls:
    """The fake `claude_call`: it fails if a second child is ever launched
    beside a live one, and can fail one launch as a child that cannot start."""
    def __init__(self):
        self.model, self.live, self.prompts, self.fail_next = Model(), 0, [], ""

    def __call__(self, model, prompt, **kw):
        assert self.live == 0, "a second child beside a live one"
        self.live += 1
        try:
            self.prompts.append(prompt)
            if self.fail_next:
                error, self.fail_next = self.fail_next, ""
                return {"ok": False, "text": "", "cost_usd": 0.0, "error": error}
            return self.model(model, prompt)
        finally:
            self.live -= 1


class Mono:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def pdir():
    root = Path(tempfile.mkdtemp(prefix="cp"))        # short: the encoded names spell out the long repos path
    yield root / "p"
    shutil.rmtree(root, ignore_errors=True)


def test_fourteen_days_of_shadow_work(tmp_path, cfg, pdir, monkeypatch):
    sim, calls, mono = Sim(), Calls(), Mono()
    monkeypatch.setattr(session, "_now", sim.now)
    repos = Path(cfg["paths"]["repos_dir"])
    for p in ("alpha", "beta", "gamma", "secret"):
        (repos / p).mkdir()
    cfg["distill"].update(mode="shadow", projects=["alpha", "beta", "gamma", "secret"], max_calls_per_day=LIMIT)
    cfg["paths"]["exclude_projects"] = ["secret"]
    events = EventStore(tmp_path / "ev.db")
    distill = Path(cfg["paths"]["mainframe_dir"]) / "distill"
    pdir.mkdir(parents=True)
    written: dict[Path, int] = {}                       # summaries in each transcript

    def transcript(n, owner, tag, count, cwd_owner=None):
        d = pdir / source.encode(repos / owner)
        d.mkdir(exist_ok=True)
        path = d / f"{sid(n)}.jsonl"
        head = [rec(type="permission-mode", mode="default", pad="p" * source._EDGE),
                rec(type="user", cwd=str(repos / (cwd_owner or owner)), uuid="c0", message={"content": "hi"})]
        path.write_bytes(("\n".join(head) + "\n").encode("utf-8"))
        for _ in range(count):
            add(path, tag)
        return path

    def add(path, tag):
        k = written[path] = written.get(path, 0) + 1
        text = f"- {tag} fact {k}.\n- {tag} detail {k}."
        with open(path, "ab") as f:
            f.write((rec(type="user", isCompactSummary=True, uuid=f"{path.stem[-4:]}-u{k}",
                         timestamp=f"{sim.day}T00:00:00Z", message={"content": text}) + "\n").encode("utf-8"))

    def daemon():
        return Distiller(cfg, Lanes(cfg), events, call=calls, projects_dir=pdir, today=sim, clock=mono)

    def rounds(d, n=ROUNDS):
        for _ in range(n):
            d.run_round()
            mono.t += 600                               # ten minutes between rounds: cooldowns expire

    def ledger():
        return [json.loads(x) for x in (distill / "attempts.jsonl").read_text("utf-8").splitlines()]

    def accounted():
        b = json.loads((distill / "budget.json").read_text("utf-8"))
        want = {f"{b['date']}#{k}" for k in range(1, b["calls"] + 1)}
        have = {x["reservation"] for x in ledger() if str(x.get("reservation")).startswith(b["date"] + "#")}
        return b, want, have

    transcript(90, "alpha", "OLDMARK", 3)               # there before the project was enabled
    spent_days = 0
    for day in range(1, DAYS + 1):
        d = daemon()                                    # the daily restart
        if day == 1:
            d.run_round()                               # the baseline: OLDMARK is old
            a1 = transcript(1, "alpha", "alpha-one", 2)
            b1 = transcript(2, "beta", "beta-one", 2)
            g1 = transcript(3, "gamma", "gamma-one", 1)
            transcript(80, "secret", "SECRETPROJ", 2)                    # allowlisted, excluded
            transcript(81, "alpha", "FOREIGNCWD", 2, cwd_owner="other")  # in alpha's directory, not alpha's
            transcript(82, "other", "OTHERPROJ", 1)                      # not allowlisted
        if day % 2 == 0:
            add(a1, "alpha-one")
        if day % 3 == 0:
            add(b1, "beta-one")
        if day in (2, 3):
            add(g1, "gamma-one")
        if day == 3:
            transcript(4, "alpha", "alpha-two", 3)
        if day == 4:                                    # alpha-one's id again, in beta, of beta's cwd
            transcript(1, "beta", "DUPCOPY", 2)
        if day == 6:
            transcript(5, "beta", "beta-two", 2)
        if day == 9:
            transcript(6, "gamma", "gamma-two", 4)
        if day == 7:                                    # a crash tears the first attempt line of the day
            real = session._append

            def torn(path, records, *a, **kw):
                if Path(path).name == "attempts.jsonl":
                    with open(path, "ab") as f:
                        f.write(json.dumps(records[0]).encode("utf-8")[:25])
                    raise Crash("mid-append")
                return real(path, records, *a, **kw)
            with monkeypatch.context() as mp:
                mp.setattr(session, "_append", torn)
                with pytest.raises(Crash):
                    d.run_round()
            d = daemon()                                # restarted the same day
        if day == 8:
            calls.fail_next = "os"                      # the first child of the day cannot start
        rounds(d)
        if day == 5:                                    # gamma-one's ledger damaged: blocked at the next start
            calls_log = distill / "sessions" / sid(3) / "run-1" / "calls.jsonl"
            body = calls_log.read_bytes()
            assert b'"pass": "audit"' in body
            calls_log.write_bytes(body.replace(b'"pass": "audit"', b'"pass": ["aud"]', 1))
            gamma_steps = json.loads((distill / "sessions" / sid(3) / "session.json").read_text("utf-8"))["steps"]
        b, want, have = accounted()
        # The stored day moves on its first reservation: a day with no call keeps the last one.
        assert b["date"] <= sim.day.isoformat() and want == have, (day, want ^ have)
        spent_days += b["date"] == sim.day.isoformat() and b["calls"] == LIMIT
        sim.next_day()
        mono.t += 86400

    st = d.status()                                     # the last day's daemon
    # Nothing excluded, foreign, old or copied was ever sent to a model.
    assert not [p for p in calls.prompts for mark in FORBIDDEN if mark in p]
    assert sorted(p.name for p in (distill / "sessions").iterdir()) == [sid(n) for n in (1, 2, 3, 4, 5, 6)]
    # Every launched call has its reservation line; the torn one was recorded at restart.
    log = ledger()
    assert len([x for x in log if "reserved_at" in x]) == len(calls.prompts)
    assert [x for x in log if x.get("outcome") == "unrecorded"] and spent_days >= 3
    # Reported once per daemon run that sees it, never bound.
    assert {e["detail"]["session"] for e in events.recent(500, kind="distill.ambiguous")} == {sid(1)}
    # Every eligible session advanced to the end of its transcript; the damaged one was blocked, kept.
    for n in (1, 2, 4, 5, 6):
        m = json.loads((distill / "sessions" / sid(n) / "session.json").read_text("utf-8"))
        assert (m["status"], m["steps"]) == ("active", written[Path(m["transcript"])]), (n, m["steps"])
    assert session.load(distill / "sessions", sid(3)).blocked and gamma_steps >= 1
    assert st["halted"] == "" and st["attempts"]["mismatch"] is False
    # The day-14 cut reproduces under the gate's rebuild check, and so does a mid-run one.
    end14 = datetime.combine(date(2026, 12, 14), datetime.max.time(), tzinfo=timezone.utc)
    mid_steps = {}
    for n in (1, 2, 4, 5, 6):
        out = session.export(distill / "sessions", sid(n), tmp_path / "x14" / str(n), until=end14)
        assert gate_check(out)["accepted"]
        record = distill / "sessions" / sid(n) / "run-1" / "state.json"
        assert (out / "run-1" / "state.json").read_bytes() == record.read_bytes()   # all committed by day 14
        mid = session.export(distill / "sessions", sid(n), tmp_path / "x07" / str(n),
                             until=datetime(2026, 12, 7, 23, 59, 59, tzinfo=timezone.utc))
        gate_check(mid)
        mid_steps[n] = json.loads((mid / "session.json").read_text("utf-8"))["steps"]
    assert mid_steps[6] == 0 and 0 < mid_steps[1] < written[Path(json.loads(
        (distill / "sessions" / sid(1) / "session.json").read_text("utf-8"))["transcript"])]
    assert calls.fail_next == ""                        # the child that could not start was retried
