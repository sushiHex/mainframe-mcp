"""The one process the distiller spawns: headless `claude -p`, isolated from the
user's setup.

A plain `claude -p` loads the user's CLAUDE.md, MCP servers and tools, and
follows them; the distiller needs a pure text-in, JSON-out call that behaves
the same on every machine. So it runs in safe mode, which loads no CLAUDE.md
(the user's own included: an empty directory and project-only settings keep
out only the project's), skills, MCP servers or user hooks, with its own
system prompt, no tools, one turn and no session file, from an empty
directory of its own. Safe mode still applies admin-managed policy settings
and the hooks of managed plugins; the marker in the child's environment makes
the capture hook skip anything it fires.

A call can be cancelled (the daemon is stopping) or time out: either kills
the child's whole process tree, taskkill /T on Windows and the process group
on POSIX, before the call returns. A Job Object would also catch a grandchild
whose parent has already exited; nothing the distiller relies on needs that.
"""
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time

from mainframe.distill import CHILD_ENV

SYSTEM = "You are a precise information extractor. You never use tools; you answer with JSON only."
ERRORS = ("missing", "timeout", "exit", "bad_json", "not_success", "cancelled", "os", "too_big", "orphan")
_POLL = 0.05            # how soon a cancel is seen
_KILL = 15.0            # taskkill's walk of the tree takes 1.7-3 s on Windows 11
_REAP = 5.0             # the longest a killed tree may take to let go of the call
_CAP = 32 * 1024 * 1024  # stdout or stderr past this kills the call: a runaway child must not fill memory


def isolated_args(model: str) -> list[str]:
    # `--safe-mode` keeps the user's customizations out (managed policy and
    # managed-plugin hooks still apply); it keeps the built-in tools, so
    # `--tools ""` removes them all (a deny list would miss any tool added
    # later). `--strict-mcp-config` with no config, and project-only settings,
    # keep the same out should safe mode ever narrow.
    return ["-p", "--model", model, "--safe-mode", "--no-session-persistence", "--max-turns", "1",
            "--system-prompt", SYSTEM, "--strict-mcp-config", "--setting-sources", "project",
            "--tools", "", "--output-format", "json"]


def _cost(res) -> float:
    """The reported cost, when it is a finite, non-negative number; else 0."""
    c = res.get("total_cost_usd") if isinstance(res, dict) else None
    if isinstance(c, bool) or not isinstance(c, (int, float)):
        return 0.0
    try:
        c = float(c)
    except OverflowError:
        return 0.0
    return c if math.isfinite(c) and c >= 0 else 0.0


def _kill_tree(proc: subprocess.Popen):
    """The child and everything it started: a grandchild holding the pipes
    would otherwise keep the call waiting after the child is gone."""
    if os.name == "nt":
        try:
            done = subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=_KILL,
                                  creationflags=subprocess.CREATE_NO_WINDOW).returncode == 0
        except (OSError, subprocess.SubprocessError):
            done = False
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)     # its own session: the group id is its pid
            done = True
        except OSError:
            done = False
    if not done:
        try:
            proc.kill()
        except OSError:
            pass


def _feed(stream, data: bytes):
    try:
        stream.write(data)
    except (OSError, ValueError):               # the child stopped reading: it exited, or was killed
        pass
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


def _drain(stream, box: dict, key: str, over: threading.Event):
    """Collects the stream to its end, up to _CAP bytes; past it, `over` is
    set and reading stops: the caller kills the child."""
    buf = bytearray()
    try:
        while chunk := stream.read1(1 << 16):
            buf += chunk
            if len(buf) > _CAP:
                over.set()
                return
    except (OSError, ValueError):
        box["broken"] = True
        return
    box[key] = bytes(buf)


def _gone(proc: subprocess.Popen) -> bool:
    try:
        proc.wait(_REAP)
        return True
    except subprocess.TimeoutExpired:
        return False


def _exchange(argv: list[str], data: bytes, timeout: float, cwd: str, env: dict,
              cancel: threading.Event | None) -> tuple[str, int, bytes]:
    """(category, returncode, stdout); category is "" when the child ran to
    its end. Each pipe is served on a thread of its own, so a cancel or a
    timeout is seen even while a write or a read is blocked. On every way out
    the child is either gone or killed and waited for; one that cannot be
    confirmed gone is `orphan`, which the call policy never retries."""
    # The daemon runs under pythonw: without CREATE_NO_WINDOW every call would
    # open a console window of its own.
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
             if os.name == "nt" else {"start_new_session": True})
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            cwd=cwd, env=env, **group)
    box, over = {}, threading.Event()
    pumps = [threading.Thread(target=_feed, args=(proc.stdin, data), name="distill-call", daemon=True),
             threading.Thread(target=_drain, args=(proc.stdout, box, "out", over), name="distill-call", daemon=True),
             threading.Thread(target=_drain, args=(proc.stderr, box, "err", over), name="distill-call", daemon=True)]
    for t in pumps:
        t.start()
    deadline, why = time.monotonic() + timeout, ""
    while any(t.is_alive() for t in pumps) or proc.poll() is None:
        left = deadline - time.monotonic()
        if left <= 0:
            why = "timeout"
        elif cancel is not None and cancel.is_set():
            why = "cancelled"
        elif over.is_set():
            why = "too_big"
        elif box.get("broken"):
            why = "os"
        if why:
            break
        alive = [t for t in pumps if t.is_alive()]
        if alive:
            alive[-1].join(min(left, _POLL))
        else:
            try:
                proc.wait(min(left, _POLL))
            except subprocess.TimeoutExpired:
                pass
    if why:
        _kill_tree(proc)
    # Reaped, bounded: a grandchild that escaped the tree may hold the pipes
    # open, and must not hold the caller too.
    for t in pumps:
        t.join(_REAP)
    if not _gone(proc):
        _kill_tree(proc)
        if not _gone(proc):
            return "orphan", -1, b""
    if why:
        return why, -1, b""
    if "out" not in box:
        return "os", -1, b""
    return "", proc.returncode, box["out"]


def claude_call(model: str, prompt: str, timeout: float = 900, command: list[str] | None = None,
                cancel: threading.Event | None = None) -> dict:
    """{ok, text, cost_usd, error}: a failure is never an empty success.

    `error` is a category, one of ERRORS: never the child's stderr or stdout,
    which can carry session text and would be logged and recorded."""
    out = {"ok": False, "text": "", "cost_usd": 0.0, "error": ""}
    if command is None:
        exe = shutil.which("claude")
        if not exe:
            return dict(out, error="missing")
        command = [exe]
    if cancel is not None and cancel.is_set():
        return dict(out, error="cancelled")
    try:
        # An empty directory of its own: no project CLAUDE.md or settings is
        # beside the child, whatever directory the caller was started from.
        with tempfile.TemporaryDirectory(prefix="mainframe-distiller-", ignore_cleanup_errors=True) as cwd:
            why, code, stdout = _exchange([*command, *isolated_args(model)], prompt.encode("utf-8"), timeout,
                                          cwd, dict(os.environ, **{CHILD_ENV: "1"}), cancel)
    except (OSError, ValueError, subprocess.SubprocessError):
        return dict(out, error="os")
    if why:
        return dict(out, error=why)
    if code != 0:
        return dict(out, error="exit")
    try:
        res = json.loads(stdout.decode("utf-8"))
    except ValueError:                          # UnicodeDecodeError included
        return dict(out, error="bad_json")
    cost = _cost(res)
    # Only a completed turn's answer is an answer: a system message, an error
    # subtype (max turns, execution error) or an empty result is not.
    if not (isinstance(res, dict) and res.get("type") == "result" and res.get("subtype") == "success"
            and not res.get("is_error") and isinstance(res.get("result"), str) and res["result"].strip()):
        return dict(out, cost_usd=cost, error="not_success")
    return dict(out, ok=True, text=res["result"], cost_usd=cost)
