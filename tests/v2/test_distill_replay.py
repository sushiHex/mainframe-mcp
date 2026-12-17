"""`mainframe distill replay`: the distiller over whole transcripts, in shadow,
for evaluation. Nothing is published; every reply is kept."""
import json
from pathlib import Path

import pytest

from mainframe.adapters import cli
from mainframe.distill import replay


def rec(**fields):
    return json.dumps(fields, separators=(",", ":"))


def transcript(path: Path, texts):
    lines = [rec(type="user", isCompactSummary=True, uuid=f"u{i}", timestamp=f"2026-12-17T10:00:{i:02d}Z",
                 message={"content": t}) for i, t in enumerate(texts, 1)]
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return path


TEXTS = ["- The watcher debounces for 2 seconds.\n- password: correct-horse-battery",
         "- The watcher debounces for 2 seconds.\n- rescan runs after a restart."]


class Model:
    """Fake `claude_call`: extract adds the summary's first fact once; audit
    changes nothing. Records every prompt."""
    def __init__(self, fail_on=None):
        self.prompts, self.fail_on = [], fail_on

    def __call__(self, model, prompt, **kw):
        self.prompts.append((model, prompt))
        if self.fail_on and self.fail_on(model, prompt):
            return {"ok": False, "text": "", "cost_usd": 0.0, "error": "exit 1: boom"}
        if model == "haiku" and "ACCEPTED:\n[]" in prompt:
            reply = {"add": [{"kind": "note", "status": "settled", "title": "debounce",
                              "statement": "The watcher debounces for 2 seconds.",
                              "evidence": "The watcher debounces for 2 seconds."}]}
        else:
            reply = {}
        return {"ok": True, "text": json.dumps(reply), "cost_usd": 0.01, "error": ""}


def test_each_run_starts_fresh_and_keeps_every_reply(tmp_path):
    t = transcript(tmp_path / "abcdef12-0000.jsonl", TEXTS)
    out = tmp_path / "out"
    model = Model()
    result = replay.replay([t], out, runs=2, call=model)
    session = out / "abcdef12-0000"
    for k in (1, 2):
        run = session / f"run-{k}"
        state = json.loads((run / "state.json").read_text(encoding="utf-8"))
        assert [a["statement"] for a in state["accepted"].values()] == ["The watcher debounces for 2 seconds."]
        calls = [json.loads(line) for line in (run / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [(c["summary"], c["pass"]) for c in calls] == [(1, "extract"), (1, "audit"), (2, "extract"), (2, "audit")]
        assert all(c["reply"] is not None and c["cost_usd"] == 0.01 for c in calls)
        assert len((run / "steps.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert result["abcdef12-0000"]["runs"][0] == {"run": 1, "summaries": 2, "live": 1, "pending": 0,
                                                  "cost_usd": 0.04, "error": ""}
    assert sorted(p.name for p in (session / "summaries").iterdir()) == ["summary-01.md", "summary-02.md"]


def test_the_model_never_sees_a_secret_and_neither_does_the_summary_copy(tmp_path):
    t = transcript(tmp_path / "s.jsonl", TEXTS)
    model = Model()
    replay.replay([t], tmp_path / "out", call=model)
    assert all("correct-horse" not in prompt for _, prompt in model.prompts)
    assert "correct-horse" not in (tmp_path / "out" / "s" / "summaries" / "summary-01.md").read_text(encoding="utf-8")


def test_first_limits_the_summaries(tmp_path):
    t = transcript(tmp_path / "s.jsonl", TEXTS)
    result = replay.replay([t], tmp_path / "out", first=1, call=Model())
    assert result["s"]["runs"][0]["summaries"] == 1


def test_a_call_that_fails_twice_stops_that_run_and_says_why(tmp_path):
    t = transcript(tmp_path / "s.jsonl", TEXTS)
    model = Model(fail_on=lambda m, p: m == "sonnet" and "rescan runs" in p)
    result = replay.replay([t], tmp_path / "out", call=model)
    run = result["s"]["runs"][0]
    assert run["summaries"] == 1 and "summary 2" in run["error"] and "boom" in run["error"]
    assert sum(1 for m, p in model.prompts if m == "sonnet" and "rescan runs" in p) == 2   # one retry


def test_a_garbled_reply_retries_the_summary_once_then_stops_the_run(tmp_path):
    t = transcript(tmp_path / "s.jsonl", TEXTS)
    model = Model()
    real = model.__call__

    def garbled_audit(m, prompt, **kw):
        r = real(m, prompt)
        return dict(r, text='{"retire": [') if m == "sonnet" else r
    result = replay.replay([t], tmp_path / "out", call=garbled_audit)
    run = result["s"]["runs"][0]
    assert run["summaries"] == 0 and "summary 1" in run["error"] and "not a JSON object" in run["error"]
    assert sum(1 for m, _ in model.prompts if m == "haiku") == 2        # the whole step was tried twice


@pytest.mark.parametrize("where", ["exists", "in_git"])
def test_the_output_must_be_new_and_outside_git(tmp_path, where):
    t = transcript(tmp_path / "s.jsonl", TEXTS)
    if where == "exists":
        out = tmp_path / "out"
        out.mkdir()
    else:
        (tmp_path / "repo" / ".git").mkdir(parents=True)
        out = tmp_path / "repo" / "out"
    with pytest.raises(ValueError):
        replay.replay([t], out, call=Model())


def test_the_cli_runs_replay_and_exits_nonzero_on_a_failed_run(tmp_path, monkeypatch, capsys):
    t = transcript(tmp_path / "s.jsonl", TEXTS)
    monkeypatch.setattr(replay, "claude_call", Model(fail_on=lambda m, p: m == "sonnet"))
    assert cli.main(["distill", "replay", str(t), "--out", str(tmp_path / "out")], config={}) == 1
    assert "summary 1" in capsys.readouterr().out
    monkeypatch.setattr(replay, "claude_call", Model())
    assert cli.main(["distill", "replay", str(t), "--out", str(tmp_path / "out2"), "--runs", "2"], config={}) == 0
