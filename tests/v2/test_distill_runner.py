"""The one process the distiller spawns: an isolated, single-turn, tool-less
`claude -p`, marked so its own hooks never capture."""
import json
import sys

from mainframe.distill import CHILD_ENV, runner

FAKE = r'''
import json, os, sys
prompt = sys.stdin.read()
with open(os.environ["FAKE_LOG"], "w", encoding="utf-8") as f:
    json.dump({"argv": sys.argv[1:], "marker": os.environ.get("MAINFRAME_DISTILLER"), "prompt": prompt}, f)
mode = os.environ.get("FAKE_MODE", "ok")
envelope = {"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.0123}
if mode == "ok":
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
    assert argv[argv.index("--max-turns") + 1] == "1" and argv[argv.index("--setting-sources") + 1] == "project"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == ""                    # no built-in tool at all
    assert not any(a.startswith("--dangerously") for a in argv)


def test_a_failed_call_is_a_failure_never_an_empty_success(tmp_path, monkeypatch):
    for mode, why in (("garbage", "not JSON"), ("exit", "exit 3"), ("system", "no result"),
                      ("empty", "no result"), ("maxturns", "no result")):
        command, _ = fake(tmp_path, monkeypatch, mode)
        r = runner.claude_call("haiku", "p", command=command)
        assert not r["ok"] and why in r["error"] and r["text"] == ""


def test_an_unreadable_cost_is_zero_not_a_crash(tmp_path, monkeypatch):
    command, _ = fake(tmp_path, monkeypatch, "badcost")
    assert runner.claude_call("haiku", "p", command=command) == {"ok": True, "text": "{}", "cost_usd": 0.0,
                                                                  "error": ""}


def test_a_timeout_is_a_failure(tmp_path, monkeypatch):
    command, _ = fake(tmp_path, monkeypatch, "slow")
    r = runner.claude_call("haiku", "p", command=command, timeout=0.5)
    assert not r["ok"] and "timed out" in r["error"]


def test_a_missing_executable_is_a_failure(monkeypatch):
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    r = runner.claude_call("haiku", "p")
    assert not r["ok"] and "claude" in r["error"]
