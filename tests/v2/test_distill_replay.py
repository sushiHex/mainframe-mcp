"""`mainframe distill replay`: the distiller over whole transcripts, in shadow,
for evaluation. Nothing is published; every reply is kept."""
import hashlib
import json
from pathlib import Path

import pytest

from mainframe.adapters import cli
from mainframe.distill import loop, replay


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
    assert sorted(p.name for p in (session / "summaries").iterdir()) == ["summary-001.md", "summary-002.md"]


def test_the_model_never_sees_a_secret_and_neither_does_the_summary_copy(tmp_path):
    t = transcript(tmp_path / "s.jsonl", TEXTS)
    model = Model()
    replay.replay([t], tmp_path / "out", call=model)
    assert all("correct-horse" not in prompt for _, prompt in model.prompts)
    assert "correct-horse" not in (tmp_path / "out" / "s" / "summaries" / "summary-001.md").read_text(encoding="utf-8")


def test_the_manifest_names_the_exact_state_machine(tmp_path):
    """Two replays with the same prompt version but different rules must not
    look alike: the loop's own source, line endings aside, is fingerprinted."""
    t = transcript(tmp_path / "s.jsonl", ["one"])
    replay.replay([t], tmp_path / "out", call=Model())
    manifest = json.loads((tmp_path / "out" / "replay.json").read_text(encoding="utf-8"))
    source_bytes = Path(loop.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert manifest["loop_sha256"] == hashlib.sha256(source_bytes).hexdigest()


def test_the_fingerprint_is_of_the_loop_that_ran_not_of_the_file_at_the_end(tmp_path, monkeypatch):
    """A checkout switched mid-replay must not relabel the run."""
    t = transcript(tmp_path / "s.jsonl", ["one"])
    before = hashlib.sha256(Path(loop.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    other = tmp_path / "other_loop.py"
    other.write_text("PROMPT_VERSION = 'something else'\n", encoding="utf-8")
    model = Model()

    def switching(*a, **kw):
        monkeypatch.setattr(loop, "__file__", str(other))
        return model(*a, **kw)
    replay.replay([t], tmp_path / "out", call=switching)
    manifest = json.loads((tmp_path / "out" / "replay.json").read_text(encoding="utf-8"))
    assert manifest["loop_sha256"] == before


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


def test_a_garbled_reply_is_a_failed_call_retried_once_then_the_run_stops(tmp_path):
    t = transcript(tmp_path / "s.jsonl", TEXTS)
    model = Model()
    real = model.__call__

    def garbled_audit(m, prompt, **kw):
        r = real(m, prompt)
        return dict(r, text='{"retire": [') if m == "sonnet" else r
    out = tmp_path / "out"
    result = replay.replay([t], out, call=garbled_audit)
    run = result["s"]["runs"][0]
    assert run["summaries"] == 0 and run["error"].startswith("summary 1 audit: ")
    assert [m for m, _ in model.prompts] == ["haiku", "sonnet", "sonnet"]   # only the bad call is repeated
    calls = [json.loads(x) for x in (out / "s" / "run-1" / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["ok"] for c in calls] == [True, False, False] and calls[1]["reply"] == '{"retire": ['


def test_a_garbled_replys_text_is_kept_in_calls_only_never_printed(tmp_path, capsys):
    """Errors carry categories: a malformed reply can quote session text."""
    t = transcript(tmp_path / "s.jsonl", TEXTS)

    def garbled(m, prompt, **kw):
        return {"ok": True, "text": "SECRET-REPLY-TEXT is not json", "cost_usd": 0.0, "error": ""}
    out = tmp_path / "out"
    lines = []
    result = replay.replay([t], out, call=garbled, echo=lines.append)
    run = result["s"]["runs"][0]
    assert run["error"] == "summary 1 extract: bad_reply"
    assert "SECRET" not in json.dumps(result) and "SECRET" not in "".join(lines)
    calls = [json.loads(x) for x in (out / "s" / "run-1" / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["reply"] for c in calls] == ["SECRET-REPLY-TEXT is not json"] * 2
    assert all("SECRET" not in c["error"] for c in calls)


def test_a_reply_that_turns_good_on_the_retry_completes_the_summary(tmp_path):
    t = transcript(tmp_path / "s.jsonl", TEXTS[:1])
    model = Model()
    real, bad = model.__call__, [True]

    def once_garbled(m, prompt, **kw):
        r = real(m, prompt)
        if m == "haiku" and bad:
            bad.pop()
            return dict(r, text="Sure! Here it is.")
        return r
    run = replay.replay([t], tmp_path / "out", call=once_garbled)["s"]["runs"][0]
    assert (run["summaries"], run["live"], run["error"]) == (1, 1, "")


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
