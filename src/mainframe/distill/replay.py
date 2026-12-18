"""`mainframe distill replay`: the distiller over whole transcripts, in shadow.

The evaluation harness for the distiller, and the first thing built: a run
publishes nothing. It writes, per session and run, the state after every
summary and every model reply in full, so a run can be scored against labels,
compared with another run, and replayed later without a model. The summaries
themselves are copied, scrubbed, for the labeller.

The output holds session text: it must be a new directory outside any Git
checkout, like `mainframe validate`'s.
"""
import json
from pathlib import Path

from mainframe.core.secrets import scrub_secrets
from mainframe.distill import loop, session, source
from mainframe.distill.runner import claude_call
from mainframe.distill.session import CallFailed
from mainframe.memory.atomic import write_atomic


def in_git_checkout(path) -> bool:
    path = Path(path).resolve()
    return any((p / ".git").exists() for p in (path, *path.parents))


def _new_output(out: Path) -> Path:
    out = Path(out).resolve()
    if in_git_checkout(out):
        raise ValueError(f"{out} is inside a Git checkout; replay output holds session text")
    if out.exists():
        raise ValueError(f"{out} already exists; replay never overwrites a run")
    out.mkdir(parents=True)
    return out


def _run(summaries, run_dir: Path, extract_model: str, audit_model: str, call) -> dict:
    """One fresh run with the session's own call policy and line formats; a
    run is never resumed, so it needs no commit point, and a failed call stays
    in calls.jsonl."""
    run_dir.mkdir()
    state, cost, done = loop.new_state(), 0.0, 0

    def record(line):
        nonlocal cost
        cost += line["cost_usd"]
        session._append(run_dir / "calls.jsonl", [line])

    error = ""
    for n, text in enumerate(summaries, 1):
        try:
            state, report = session.run_step(state, text, n, call, record, extract_model, audit_model)
        except CallFailed as e:
            error = str(e)
            break
        done = n
        write_atomic(run_dir / "state.json", json.dumps(state, indent=1, ensure_ascii=False))
        session._append(run_dir / "steps.jsonl", [session.step_line(n, state, report)])
    return {"summaries": done, "live": len(state["accepted"]), "pending": len(state["pending"]),
            "cost_usd": round(cost, 4), "error": error}


def replay(transcripts, out, runs: int = 1, first: int = 0, extract_model: str = "haiku",
           audit_model: str = "sonnet", call=None, echo=lambda line: None) -> dict:
    """{session: {"summaries": n, "runs": [per-run result]}}; see the module doc."""
    call = call or claude_call
    # The prompt version names the prompts; the loop's source names every rule
    # applied to the replies, so two replays compare only when both match. It
    # is read before the first call: a checkout switched mid-run must not
    # relabel the run.
    _, loop_sha256 = session.running_pin()
    out = _new_output(out)
    result = {}
    for t in map(Path, transcripts):
        found, _ = source.read_summaries(t)
        texts = [scrub_secrets(s.text) for s in (found[:first] if first else found)]
        d = out / t.stem
        (d / "summaries").mkdir(parents=True)
        for n, (s, text) in enumerate(zip(found, texts), 1):
            session.write_summary(d / "summaries", n, s, text)
        result[t.stem] = {"summaries": len(texts), "runs": []}
        for k in range(1, runs + 1):
            r = {"run": k, **_run(texts, d / f"run-{k}", extract_model, audit_model, call)}
            result[t.stem]["runs"].append(r)
            echo(json.dumps({"session": t.stem, **r}))
    (out / "replay.json").write_text(json.dumps({"prompt_version": loop.PROMPT_VERSION, "loop_sha256": loop_sha256,
                                                 "extract_model": extract_model, "audit_model": audit_model,
                                                 "result": result}, indent=1),
                                     encoding="utf-8")
    return result
