"""`mainframe distill replay`: the distiller over whole transcripts, in shadow.

The evaluation harness for the distiller, and the first thing built: a run
publishes nothing. It writes, per session and run, the state after every
summary and every model reply in full, so a run can be scored against labels,
compared with another run, and replayed later without a model. The summaries
themselves are copied, scrubbed, for the labeller.

The output holds session text: it must be a new directory outside any Git
checkout, like `mainframe validate`'s.
"""
import hashlib
import json
from pathlib import Path

from mainframe.core.secrets import scrub_secrets
from mainframe.distill import loop, source
from mainframe.distill.runner import claude_call


class CallFailed(Exception):
    pass


def _new_output(out: Path) -> Path:
    out = Path(out).resolve()
    if any((p / ".git").exists() for p in (out, *out.parents)):
        raise ValueError(f"{out} is inside a Git checkout; replay output holds session text")
    if out.exists():
        raise ValueError(f"{out} already exists; replay never overwrites a run")
    out.mkdir(parents=True)
    return out


def _append(path: Path, record: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run(summaries, run_dir: Path, extract_model: str, audit_model: str, call) -> dict:
    run_dir.mkdir()
    state, cost, done = loop.new_state(), 0.0, 0

    def model(name, which, n):
        def ask(prompt):
            nonlocal cost
            for _ in range(2):                  # one retry: a transient failure is common, a second is not
                r = call(name, prompt)
                cost += r["cost_usd"]
                error = r["error"]
                if r["ok"]:                     # a reply the loop cannot use is a failed call too
                    try:
                        loop.parse(r["text"], loop.OPS[which])
                    except loop.BadReply as e:
                        error = str(e)
                _append(run_dir / "calls.jsonl", {"summary": n, "pass": which, "model": name,
                                                  "ok": not error, "cost_usd": r["cost_usd"], "error": error,
                                                  "reply": r["text"] if r["ok"] else None})
                if not error:
                    return r["text"]
            # The state is cumulative: a summary skipped would silently change every later one.
            raise CallFailed(f"summary {n} {which}: {error}")
        return ask

    error = ""
    for n, text in enumerate(summaries, 1):
        try:
            state, report = loop.step(state, text, n, model(extract_model, "extract", n),
                                      model(audit_model, "audit", n))
        except CallFailed as e:
            error = str(e)
            break
        done = n
        (run_dir / "state.json").write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
        _append(run_dir / "steps.jsonl", {"summary": n, **report, "live": len(state["accepted"]),
                                          "pending": len(state["pending"])})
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
    loop_sha256 = hashlib.sha256(Path(loop.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = _new_output(out)
    result = {}
    for t in map(Path, transcripts):
        found, _ = source.read_summaries(t)
        texts = [scrub_secrets(s.text) for s in (found[:first] if first else found)]
        session = out / t.stem
        (session / "summaries").mkdir(parents=True)
        for n, (s, text) in enumerate(zip(found, texts), 1):
            (session / "summaries" / f"summary-{n:02d}.md").write_text(f"<!-- {s.timestamp} {s.uuid} -->\n{text}",
                                                                      encoding="utf-8")
        result[t.stem] = {"summaries": len(texts), "runs": []}
        for k in range(1, runs + 1):
            r = {"run": k, **_run(texts, session / f"run-{k}", extract_model, audit_model, call)}
            result[t.stem]["runs"].append(r)
            echo(json.dumps({"session": t.stem, **r}))
    (out / "replay.json").write_text(json.dumps({"prompt_version": loop.PROMPT_VERSION, "loop_sha256": loop_sha256,
                                                 "extract_model": extract_model, "audit_model": audit_model,
                                                 "result": result}, indent=1),
                                     encoding="utf-8")
    return result
