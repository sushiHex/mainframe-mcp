"""The one process the distiller spawns: an isolated, single-turn, tool-less
`claude -p`, marked so its own hooks never capture."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from mainframe.distill import CHILD_ENV, runner, session

FAKE = r'''
import json, os, sys
prompt = sys.stdin.read()
with open(os.environ["FAKE_LOG"], "w", encoding="utf-8") as f:
    json.dump({"argv": sys.argv[1:], "marker": os.environ.get("MAINFRAME_DISTILLER"), "prompt": prompt,
               "cwd": os.getcwd(), "cwd_entries": os.listdir(".")}, f)
mode = os.environ.get("FAKE_MODE", "ok")
envelope = {"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.0123}
if mode.startswith("cost="):
    sys.stdout.write('{"type": "result", "subtype": "success", "is_error": false, "result": "{}", '
                     '"total_cost_usd": ' + mode[5:] + '}')
elif mode == "badbytes":
    sys.stdout.flush()
    sys.stdout.buffer.write(b'{"type": "result", "subtype": "success", "result": "\xff{}"}')
elif mode == "ok":
    print(json.dumps(dict(envelope, result="{\"add\": []}")))
elif mode == "garbage":
    print("not json")
elif mode == "system":
    print(json.dumps({"type": "system", "result": "diagnostic"}))
elif mode == "empty":
    print(json.dumps(dict(envelope, result="")))
elif mode == "maxturns":
    print(json.dumps(dict(envelope, subtype="error_max_turns", result="partial")))
elif mode == "badcost":
    print(json.dumps(dict(envelope, result="{}", total_cost_usd="n/a")))
elif mode == "slow":
    import time; time.sleep(5)
else:
    sys.exit(3)
'''


def fake(tmp_path, monkeypatch, mode="ok"):
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE, encoding="utf-8")
    log = tmp_path / "log.json"
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("FAKE_MODE", mode)
    return [sys.executable, str(script)], log


def test_the_call_is_isolated_marked_and_fed_on_stdin(tmp_path, monkeypatch):
    command, log = fake(tmp_path, monkeypatch)
    r = runner.claude_call("haiku", "the prompt", command=command)
    assert r == {"ok": True, "text": '{"add": []}', "cost_usd": 0.0123, "error": ""}
    seen = json.loads(log.read_text(encoding="utf-8"))
    argv = seen["argv"]
    assert seen["prompt"] == "the prompt" and seen["marker"] == "1" and CHILD_ENV == "MAINFRAME_DISTILLER"
    assert argv[:3] == ["-p", "--model", "haiku"]
    for flag in ("--no-session-persistence", "--strict-mcp-config", "--system-prompt"):
        assert flag in argv
    assert "--safe-mode" in argv            # no CLAUDE.md, user-level included; verified live, not by this fake
    assert argv[argv.index("--max-turns") + 1] == "1" and argv[argv.index("--setting-sources") + 1] == "project"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == ""                    # no built-in tool at all
    assert not any(a.startswith("--dangerously") for a in argv)


def test_a_failed_call_is_a_failure_never_an_empty_success(tmp_path, monkeypatch):
    for mode, why in (("garbage", "bad_json"), ("exit", "exit"), ("system", "not_success"),
                      ("empty", "not_success"), ("maxturns", "not_success")):
        command, _ = fake(tmp_path, monkeypatch, mode)
        r = runner.claude_call("haiku", "p", command=command)
        assert not r["ok"] and r["error"] == why and r["text"] == ""


def test_an_unreadable_cost_is_zero_not_a_crash(tmp_path, monkeypatch):
    command, _ = fake(tmp_path, monkeypatch, "badcost")
    assert runner.claude_call("haiku", "p", command=command) == {"ok": True, "text": "{}", "cost_usd": 0.0,
                                                                  "error": ""}


@pytest.mark.parametrize("cost", ['"0.0123"', "true", "1e999", "-1", "1" + "0" * 400])
def test_only_a_finite_non_negative_number_is_a_cost(tmp_path, monkeypatch, cost):
    command, _ = fake(tmp_path, monkeypatch, "cost=" + cost)
    r = runner.claude_call("haiku", "p", command=command)
    assert r["ok"] and r["cost_usd"] == 0.0


def test_output_that_is_not_utf8_is_a_failure_not_a_crash(tmp_path, monkeypatch):
    command, _ = fake(tmp_path, monkeypatch, "badbytes")
    r = runner.claude_call("haiku", "p", command=command)
    assert isinstance(r, dict) and not r["ok"] and r["error"] == "bad_json"


def test_the_child_runs_in_an_empty_directory_of_its_own(tmp_path, monkeypatch):
    """No CLAUDE.md, settings or repository is ever beside the child, whatever
    directory the daemon was started from."""
    (tmp_path / "CLAUDE.md").write_text("project instructions", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    command, log = fake(tmp_path, monkeypatch)
    runner.claude_call("haiku", "p", command=command)
    seen = json.loads(log.read_text(encoding="utf-8"))
    assert Path(seen["cwd"]).resolve() != tmp_path.resolve() and seen["cwd_entries"] == []


def test_a_timeout_is_a_failure(tmp_path, monkeypatch):
    command, _ = fake(tmp_path, monkeypatch, "slow")
    r = runner.claude_call("haiku", "p", command=command, timeout=0.5)
    assert not r["ok"] and r["error"] == "timeout"


def test_a_missing_executable_is_a_failure(monkeypatch):
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    r = runner.claude_call("haiku", "p")
    assert not r["ok"] and r["error"] == "missing"


def test_a_command_that_cannot_start_is_an_os_failure(tmp_path):
    r = runner.claude_call("haiku", "p", command=[str(tmp_path / "no-such-claude.exe")])
    assert not r["ok"] and r["error"] == "os"


# --- the child as a process tree: cancel, timeout, large I/O ------------------

CHILD = Path(__file__).with_name("fake_claude_child.py")
SECRET = "SESSION-TEXT-IN-STDERR"
# The longest a stopped call may take to return: the runner's own bounds on a
# kill, since the call waits for it so that nothing of the tree outlives it.
# taskkill's walk takes 1.7-3 s on an idle Windows 11, more on a loaded one; the
# children here would sleep for 60.
PROMPT = runner._KILL + runner._REAP


def child(tmp_path, monkeypatch, mode):
    pids = tmp_path / "pids.txt"
    monkeypatch.setenv("FAKE_MODE", mode)
    monkeypatch.setenv("FAKE_PIDS", str(pids))
    return [sys.executable, str(CHILD)], pids


def read_pids(path: Path, count: int, within: float = 30.0) -> list[int]:
    end = time.monotonic() + within
    while True:
        if path.exists():
            found = [int(x) for x in path.read_text(encoding="utf-8").split()]
            if len(found) >= count:
                return found
        if time.monotonic() >= end:
            raise AssertionError(f"fewer than {count} pids were written")
        time.sleep(0.02)


def alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))) and code.value == 259
        finally:
            k32.CloseHandle(ctypes.c_void_p(h))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def gone(pid: int, within: float = 3.0) -> bool:
    # An orphan is reaped by init on POSIX a moment after its parent dies.
    end = time.monotonic() + within
    while alive(pid):
        if time.monotonic() > end:
            return False
        time.sleep(0.05)
    return True


def kill_all(pids: Path):
    for pid in ([int(x) for x in pids.read_text(encoding="utf-8").split()] if pids.exists() else []):
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def timed_from_start(monkeypatch, pids: Path, count: int):
    """The call's timeout runs from when its processes are up: how long they
    take to start is the machine's load, not the runner's behaviour."""
    real = runner._serve

    def serve(*args):
        read_pids(pids, count)
        return real(*args)
    monkeypatch.setattr(runner, "_serve", serve)


def call_in_thread(**kw):
    box = {}
    t = threading.Thread(target=lambda: box.update(r=runner.claude_call("haiku", **kw)), daemon=True)
    t.start()
    return t, box


@pytest.mark.parametrize("prompt", ["p", "y" * (5 * 1024 * 1024)])
def test_cancel_during_a_call_returns_cancelled_promptly(tmp_path, monkeypatch, prompt):
    """The large prompt is never read by the child: cancel works while the
    stdin write is blocked."""
    command, pids = child(tmp_path, monkeypatch, "sleep")
    cancel = threading.Event()
    t, box = call_in_thread(prompt=prompt, command=command, cancel=cancel, timeout=60)
    (pid,) = read_pids(pids, 1)
    cancel.set()
    t.join(PROMPT)
    assert not t.is_alive()
    assert box["r"] == {"ok": False, "text": "", "cost_usd": 0.0, "error": "cancelled"}
    assert gone(pid)


def test_cancel_kills_a_grandchild_that_holds_the_pipes(tmp_path, monkeypatch):
    command, pids = child(tmp_path, monkeypatch, "tree")
    cancel = threading.Event()
    t, box = call_in_thread(prompt="p", command=command, cancel=cancel, timeout=60)
    found = read_pids(pids, 2)
    assert all(alive(p) for p in found)
    cancel.set()
    t.join(PROMPT)
    assert not t.is_alive()
    assert box["r"]["error"] == "cancelled"
    assert all(gone(p) for p in found)


def test_a_timeout_kills_the_whole_tree(tmp_path, monkeypatch):
    command, pids = child(tmp_path, monkeypatch, "tree")
    timed_from_start(monkeypatch, pids, 2)
    t, box = call_in_thread(prompt="p", command=command, timeout=0.2)
    found = read_pids(pids, 2)
    t.join(PROMPT)
    assert not t.is_alive()
    assert box["r"]["error"] == "timeout" and not box["r"]["ok"]
    assert all(gone(p) for p in found)


def test_a_cancel_set_before_the_call_starts_nothing(tmp_path, monkeypatch):
    command, pids = child(tmp_path, monkeypatch, "sleep")
    cancel = threading.Event()
    cancel.set()
    assert runner.claude_call("haiku", "p", command=command, cancel=cancel)["error"] == "cancelled"
    assert not pids.exists()


def test_a_large_prompt_and_output_complete_without_deadlock(tmp_path, monkeypatch):
    command, _ = child(tmp_path, monkeypatch, "big")
    prompt = "y" * (5 * 1024 * 1024)
    t, box = call_in_thread(prompt=prompt, command=command, cancel=threading.Event(), timeout=60)
    t.join(30)
    assert not t.is_alive()
    r = box["r"]
    assert r["ok"] and r["cost_usd"] == 0.5 and r["error"] == ""
    assert r["text"] == f"{len(prompt)}:" + "x" * (5 * 1024 * 1024)


@pytest.mark.parametrize("mode, category", [("stderr", "exit"), ("garbage", "bad_json"),
                                            ("refused", "not_success")])
def test_an_error_is_a_category_never_the_childs_output(tmp_path, monkeypatch, mode, category):
    """stderr and stdout can carry session text; the error is logged and
    recorded, so it names only what went wrong."""
    command, _ = child(tmp_path, monkeypatch, mode)
    r = runner.claude_call("haiku", "p", command=command)
    assert r == {"ok": False, "text": "", "cost_usd": 0.0, "error": category}
    assert SECRET not in json.dumps(r)


def test_the_call_policy_never_retries_a_real_cancelled_call(tmp_path, monkeypatch):
    command, pids = child(tmp_path, monkeypatch, "sleep")
    cancel = threading.Event()
    attempts, lines = [], []

    def call(model, prompt):
        attempts.append(model)
        threading.Thread(target=lambda: (read_pids(pids, 1), cancel.set()), daemon=True).start()
        return runner.claude_call(model, prompt, command=command, cancel=cancel, timeout=60)

    with pytest.raises(session.Cancelled):
        session.ask(call, "haiku", "extract", 1, "p", lines.append)
    assert attempts == ["haiku"] and [x["error"] for x in lines] == ["cancelled"]
    assert all(gone(p) for p in read_pids(pids, 1, within=0))


def test_a_failure_serving_the_pipes_kills_the_child_before_returning(tmp_path, monkeypatch):
    """The call must never return with its child still running: the policy
    would launch the retry beside it."""
    import subprocess

    class Unreadable:
        def __init__(self, real):
            self.real = real

        def read1(self, n=-1):
            raise OSError("the pipe broke")
        read = read1

        def close(self):
            self.real.close()

    class Broken(subprocess.Popen):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if self.stdout is not None:                       # not taskkill's own Popen
                self.stdout = Unreadable(self.stdout)
                started.append(self.pid)

        def communicate(self, *a, **kw):
            raise OSError("the pipe broke")
    started = []
    monkeypatch.setattr(runner.subprocess, "Popen", Broken)
    command, _ = child(tmp_path, monkeypatch, "sleep")
    r = runner.claude_call("haiku", "p", command=command, timeout=60)
    assert r["error"] == "os" and gone(started[0], within=1.0)


def test_output_past_the_cap_kills_the_call(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_CAP", 2 * 1024 * 1024)       # the child answers 5 MiB
    command, pids = child(tmp_path, monkeypatch, "big")
    r = runner.claude_call("haiku", "y" * 10, command=command, timeout=60)
    assert r == {"ok": False, "text": "", "cost_usd": 0.0, "error": "too_big"}
    assert gone(read_pids(pids, 1, within=0)[0])


def test_a_child_that_cannot_be_killed_is_an_orphan_and_never_retried(tmp_path, monkeypatch):
    command, pids = child(tmp_path, monkeypatch, "sleep")
    timed_from_start(monkeypatch, pids, 1)
    monkeypatch.setattr(runner, "_kill_tree", lambda proc: None)      # the kill fails
    monkeypatch.setattr(runner, "_REAP", 0.2)
    attempts, lines = [], []

    def call(model, prompt):
        attempts.append(model)
        return runner.claude_call(model, prompt, command=command, timeout=0.5)
    try:
        with pytest.raises(session.CallFailed) as e:
            session.ask(call, "haiku", "extract", 1, "p", lines.append)
        assert e.value.category == "orphan" and attempts == ["haiku"]
        assert [x["error"] for x in lines] == ["orphan"]
    finally:
        kill_all(pids)


@pytest.mark.skipif(os.name != "nt", reason="Windows creation flags")
def test_no_child_opens_a_console_window(monkeypatch):
    """The daemon runs under pythonw: a console child would open a window per
    call. The call keeps its own process group, for the tree kill."""
    import subprocess
    seen = {}

    def popen(*a, **kw):
        seen.update(kw)
        raise OSError("not started")
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    assert runner.claude_call("haiku", "p", command=["claude"])["error"] == "os"
    assert seen["creationflags"] & subprocess.CREATE_NO_WINDOW
    assert seen["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP

    def run(*a, **kw):
        seen["taskkill"] = kw["creationflags"]
        return subprocess.CompletedProcess(a, 0)
    monkeypatch.setattr(runner.subprocess, "run", run)
    runner._kill_tree(type("Proc", (), {"pid": 1, "kill": lambda self: None})())
    assert seen["taskkill"] & subprocess.CREATE_NO_WINDOW


def test_a_pump_that_cannot_start_never_leaves_the_child_running(tmp_path, monkeypatch):
    """Everything after the child starts is inside one cleanup: a pump
    thread that cannot start still kills and reaps it."""
    real, made = threading.Thread, []

    class Failing(real):
        def start(self):
            if self.name == "distill-call":
                made.append(self)
                if len(made) == 2:
                    read_pids(pids, 1)                      # with the child up, not killed before it began
                    raise RuntimeError("can't start new thread")
            super().start()
    command, pids = child(tmp_path, monkeypatch, "sleep")
    monkeypatch.setattr(runner.threading, "Thread", Failing)
    try:
        r = runner.claude_call("haiku", "p", command=command, timeout=60)
        assert r["error"] == "os" and gone(read_pids(pids, 1, within=0)[0])
    finally:
        kill_all(pids)


@pytest.mark.skipif(os.name != "nt", reason="the tree is confirmed by parent links on Windows")
def test_a_descendant_the_root_kill_missed_is_killed_and_confirmed_gone(tmp_path, monkeypatch):
    command, pids = child(tmp_path, monkeypatch, "tree")
    timed_from_start(monkeypatch, pids, 2)
    monkeypatch.setattr(runner, "_kill_tree", lambda proc: proc.kill())     # the child only
    monkeypatch.setattr(runner, "_REAP", 1.0)
    try:
        r = runner.claude_call("haiku", "p", command=command, timeout=0.2)
        assert r["error"] == "timeout"
        assert all(gone(p) for p in read_pids(pids, 2, within=0))
    finally:
        kill_all(pids)


@pytest.mark.skipif(os.name != "nt", reason="the tree is confirmed by parent links on Windows")
def test_a_descendant_that_outlives_every_kill_is_an_orphan(tmp_path, monkeypatch):
    command, pids = child(tmp_path, monkeypatch, "tree")
    timed_from_start(monkeypatch, pids, 2)
    monkeypatch.setattr(runner, "_kill_tree", lambda proc: proc.kill())     # the grandchild survives it
    monkeypatch.setattr(runner, "_kill_pid", lambda pid: None, raising=False)
    monkeypatch.setattr(runner, "_REAP", 0.5)
    try:
        assert runner.claude_call("haiku", "p", command=command, timeout=0.2)["error"] == "orphan"
    finally:
        kill_all(pids)


def test_an_overflow_seen_only_as_the_pumps_end_is_never_a_success(tmp_path, monkeypatch):
    real = runner._drain

    def late(stream, box, key, over):
        real(stream, box, key, threading.Event())
        if key == "err":
            time.sleep(0.3)             # the child has exited by now
            over.set()                  # and the flag lands as the last pump ends: no loop pass sees it
    monkeypatch.setattr(runner, "_drain", late)
    command, _ = fake(tmp_path, monkeypatch, "ok")
    r = runner.claude_call("haiku", "p", command=command, timeout=60)
    assert r == {"ok": False, "text": "", "cost_usd": 0.0, "error": "too_big"}


def test_too_big_is_never_retried_and_reaches_the_caller_as_too_big():
    attempts, lines = [], []

    def call(model, prompt):
        attempts.append(model)
        return {"ok": False, "text": "", "cost_usd": 0.0, "error": "too_big"}
    with pytest.raises(session.CallFailed) as e:
        session.ask(call, "haiku", "extract", 1, "p", lines.append)
    assert e.value.category == "too_big" and attempts == ["haiku"]
