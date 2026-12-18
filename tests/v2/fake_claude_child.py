"""A synthetic stand-in for `claude -p`, for the runner's process tests.

FAKE_MODE picks the behaviour; FAKE_PIDS, when set, names a file this process
appends its pid to (and a grandchild's, in `tree`), one per line.
"""
import json
import os
import subprocess
import sys
import time

BIG = 5 * 1024 * 1024
SECRET = "SESSION-TEXT-IN-STDERR"


def note_pid(pid: int):
    path = os.environ.get("FAKE_PIDS")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{pid}\n")


def main():
    mode = os.environ.get("FAKE_MODE", "sleep")
    note_pid(os.getpid())
    if mode == "sleep":                 # reads nothing: a large prompt blocks the writer
        time.sleep(60)
    elif mode == "tree":
        # The grandchild inherits stdout and stderr, so the pipes stay open
        # for as long as it lives, whatever happens to this process.
        env = dict(os.environ, FAKE_MODE="sleep")
        subprocess.Popen([sys.executable, os.path.abspath(__file__)], stdin=subprocess.DEVNULL,
                         stdout=sys.stdout, stderr=sys.stderr, env=env)
        time.sleep(60)
    elif mode == "big":
        # Fills stderr before reading stdin, then answers with a large result:
        # a caller that does not drain both pipes while it writes deadlocks.
        sys.stderr.write("e" * (1024 * 1024))
        sys.stderr.flush()
        prompt = sys.stdin.buffer.read()
        sys.stdout.write(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                                     "result": f"{len(prompt)}:" + "x" * BIG, "total_cost_usd": 0.5}))
    elif mode == "stderr":
        sys.stdin.read()
        sys.stderr.write(SECRET)
        sys.exit(3)
    elif mode == "garbage":
        sys.stdin.read()
        sys.stdout.write("not json " + SECRET)
    elif mode == "refused":
        sys.stdin.read()
        sys.stdout.write(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True,
                                     "result": SECRET}))


if __name__ == "__main__":
    main()
