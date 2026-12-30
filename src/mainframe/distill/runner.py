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
on POSIX, before the call returns, and what the kill left is looked for and
killed again: a tree that cannot be confirmed gone is `orphan`. A Job Object
would also catch a grandchild whose parent has already exited; nothing the
distiller relies on needs that.
"""
import functools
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


def _taskkill(pid: int) -> bool:
    try:
        return subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=_KILL,
                              creationflags=subprocess.CREATE_NO_WINDOW).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _kill_pid(pid: int):
    """One process the root's kill left running. On Windows each one found is
    killed by itself, at once: a taskkill walk takes seconds."""
    if os.name == "nt":
        k, ctypes, _, _ = _k32()
        h = k.OpenProcess(_TERMINATE, False, pid)
        if h:
            k.TerminateProcess(h, 1)
            k.CloseHandle(h)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass


def _kill_tree(proc: subprocess.Popen):
    """The child and everything it started: a grandchild holding the pipes
    would otherwise keep the call waiting after the child is gone."""
    if os.name == "nt":
        done = _taskkill(proc.pid)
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


# --- the tree, confirmed gone (Windows: parent links of a process snapshot) ---

_SNAPPROCESS, _TERMINATE, _QUERY, _STILL_ACTIVE, _NO_SUCH_PROCESS = 0x2, 0x1, 0x1000, 259, 87
_SKEW = 2 * 10 ** 7                 # 2 s in FILETIME units: a clock stepped back must not hide a descendant


@functools.cache
def _k32():
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    ft = ctypes.POINTER(wintypes.FILETIME)
    k.CreateToolhelp32Snapshot.argtypes, k.CreateToolhelp32Snapshot.restype = [wintypes.DWORD] * 2, ctypes.c_void_p
    for f in (k.Process32FirstW, k.Process32NextW):
        f.argtypes, f.restype = [ctypes.c_void_p, ctypes.POINTER(Entry)], wintypes.BOOL
    k.OpenProcess.argtypes, k.OpenProcess.restype = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], ctypes.c_void_p
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    k.TerminateProcess.argtypes = [ctypes.c_void_p, wintypes.UINT]
    k.GetProcessTimes.argtypes = [ctypes.c_void_p, ft, ft, ft, ft]
    k.GetSystemTimeAsFileTime.argtypes = [ft]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    return k, ctypes, wintypes, Entry


def _filetime(t) -> int:
    return (t.dwHighDateTime << 32) | t.dwLowDateTime


def _now_filetime() -> int:
    if os.name != "nt":
        return 0
    k, ctypes, wintypes, _ = _k32()
    t = wintypes.FILETIME()
    k.GetSystemTimeAsFileTime(ctypes.byref(t))
    return _filetime(t)


def _links() -> dict[int, int] | None:
    """{pid: parent pid} of every process, or None when they cannot be listed."""
    k, ctypes, _, Entry = _k32()
    snap = k.CreateToolhelp32Snapshot(_SNAPPROCESS, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return None
    try:
        e, out = Entry(), {}
        e.dwSize = ctypes.sizeof(Entry)
        ok = k.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            out[e.th32ProcessID] = e.th32ParentProcessID
            ok = k.Process32NextW(snap, ctypes.byref(e))
        return out or None
    finally:
        k.CloseHandle(snap)


def _state(pid: int, since: int) -> str:
    """"live", "gone", or "old": started before the call, so its parent link
    to a reused pid is stale. A process that cannot be asked counts as live."""
    k, ctypes, wintypes, _ = _k32()
    h = k.OpenProcess(_QUERY, False, pid)
    if not h:
        return "gone" if ctypes.get_last_error() == _NO_SUCH_PROCESS else "live"
    try:
        code = wintypes.DWORD()
        if not k.GetExitCodeProcess(h, ctypes.byref(code)):
            return "live"
        if code.value != _STILL_ACTIVE:
            return "gone"
        times = [wintypes.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(h, *(ctypes.byref(t) for t in times)):
            return "live"
        return "live" if _filetime(times[0]) >= since - _SKEW else "old"
    finally:
        k.CloseHandle(h)


def _survivors(pid: int, since: int, known=frozenset()) -> set[int] | None:
    """The processes started by the child `pid`, at any depth, that still
    run; None when that cannot be known, which is never taken for none.
    Windows: by the parent links of a snapshot, from `pid` and from `known`
    (the tree as seen before the kill: once a process in the middle has
    exited, nothing links what it started back to `pid`); only processes
    started since the call began, so a reused pid's stale link is not
    followed. POSIX: the child's process group."""
    if os.name != "nt":
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return set()
        except OSError:
            pass
        return {pid}
    links = _links()
    if links is None:
        return None
    kids: dict[int, list[int]] = {}
    for p, parent in links.items():
        if p != parent:
            kids.setdefault(parent, []).append(p)
    out, seen, todo = set(), {pid}, [pid]
    for p in known:
        if p not in seen:
            seen.add(p)
            todo.append(p)
            if p in links and _state(p, since) == "live":
                out.add(p)
    while todo:
        for c in kids.get(todo.pop(), ()):
            if c in seen:
                continue
            seen.add(c)
            st = _state(c, since)
            if st != "old":
                todo.append(c)
                if st == "live":
                    out.add(c)
    return out


def _stop(proc: subprocess.Popen, since: int) -> set[int] | None:
    """Kills the child's tree; the tree as it was just before, or None."""
    tree = _survivors(proc.pid, since)
    _kill_tree(proc)
    return tree


def _ended(proc: subprocess.Popen, since: int, tree: set[int] | None, killed: bool) -> bool:
    """True once the child is reaped and, after a kill, nothing it started
    still runs: what the root's kill left is killed by pid and looked for
    again. A tree that could not be listed is not confirmed. False is `orphan`."""
    if not _gone(proc):
        more = _stop(proc, since)
        tree = None if more is None or (killed and tree is None) else (tree or set()) | more
        killed = True
        if not _gone(proc):
            return False
    if not killed:
        return True
    if tree is None:
        return False
    left = _survivors(proc.pid, since, tree)
    if left:
        for pid in left:
            _kill_pid(pid)
        end = time.monotonic() + _REAP
        while (left := _survivors(proc.pid, since, tree)) and time.monotonic() < end:
            time.sleep(_POLL)
    return left == set()




def _serve(proc, pumps, box: dict, over: threading.Event, timeout: float, cancel) -> str:
    """Waits for the child's end; the reason to stop it early, or ""."""
    deadline = time.monotonic() + timeout
    while any(t.is_alive() for t in pumps) or proc.poll() is None:
        left = deadline - time.monotonic()
        if left <= 0:
            return "timeout"
        if cancel is not None and cancel.is_set():
            return "cancelled"
        if over.is_set():
            return "too_big"
        if box.get("broken"):
            return "os"
        alive = [t for t in pumps if t.is_alive()]
        if alive:
            alive[-1].join(min(left, _POLL))
        else:
            try:
                proc.wait(min(left, _POLL))
            except subprocess.TimeoutExpired:
                pass
    return ""


def _exchange(argv: list[str], data: bytes, timeout: float, cwd: str, env: dict,
              cancel: threading.Event | None) -> tuple[str, int, bytes]:
    """(category, returncode, stdout); category is "" when the child ran to
    its end. Each pipe is served on a thread of its own, so a cancel or a
    timeout is seen even while a write or a read is blocked. Everything after
    the child starts is inside one cleanup: on every way out it is reaped, and
    once killed, its whole tree is confirmed gone. A child or descendant that
    cannot be confirmed gone is `orphan`, which the call policy never retries
    and the worker stops on."""
    # The daemon runs under pythonw: without CREATE_NO_WINDOW every call would
    # open a console window of its own.
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
             if os.name == "nt" else {"start_new_session": True})
    since = _now_filetime()
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            cwd=cwd, env=env, **group)
    box, over, pumps, why = {}, threading.Event(), [], "os"
    try:
        for target, args in ((_feed, (proc.stdin, data)), (_drain, (proc.stdout, box, "out", over)),
                             (_drain, (proc.stderr, box, "err", over))):
            t = threading.Thread(target=target, args=args, name="distill-call", daemon=True)
            t.start()
            pumps.append(t)
        why = _serve(proc, pumps, box, over, timeout, cancel)
    except Exception:                       # a pump that cannot start, a defect: the child is still stopped
        why = "os"
    finally:
        tree = _stop(proc, since) if why else set()
        # Reaped, bounded: a grandchild that escaped the tree may hold the pipes
        # open, and must not hold the caller too.
        for t in pumps:
            t.join(_REAP)
        ended = _ended(proc, since, tree, killed=bool(why))
    if not ended:
        return "orphan", -1, b""
    if why:
        return why, -1, b""
    if over.is_set():                       # set as the last pump ended, after the loop's last look
        return "too_big", -1, b""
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
