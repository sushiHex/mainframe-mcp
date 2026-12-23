"""The Claude Code capture hooks (spec 5.1): zero-VRAM extractive capture.

A capture covers one SEGMENT of a session: the transcript after the last
point already accounted for -- its last compaction (a `compact_boundary`
record) or the record a previous capture of it ended at (its `through`) --
or from its start. Long sessions are compacted many times and rarely end, so
one capture per session would be a capture a week, its "task" the session's
first prompt. `mainframe hook pre-compact` captures what a compaction is about
to summarize; `mainframe hook session-end` captures what is left. A compaction
that fails, or a session resumed after it ended, is picked up where the last
capture stopped: nothing is captured twice and nothing is skipped.

Each reads the hook event JSON on stdin ({session_id, transcript_path, cwd,
reason | trigger}), parses the segment within `capture.max_transcript_bytes`,
applies the gate, and exclusive-creates
ONE scrubbed file through the same writer the MCP tool and the CLI use
(`write_capture`) -- so a hook capture has exactly their shape: one frontmatter
block, one `capture_id`, sections in the body. It contacts no daemon: the
capture root is a watch root and the periodic rescan is the backstop, and the
WAL event store is multi-writer precisely so an out-of-process hook can append
`capture.written` itself. (REST `/capture` could not carry this provenance
anyway: it records `rest` for whatever posts to it, by design.)

Every decision is one line in `<mainframe_dir>/hook.log`. `main` never raises:
a capture is never worth a broken session teardown or compaction. Nothing here
may import the store, the models or the MCP stack: SessionEnd's default hook
timeout is 1.5 s (test_capture_hook pins the import set).
"""

import json
import os
import re
import sys
from datetime import datetime
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

from mainframe.config import DEFAULTS, load_config
from mainframe.distill import CHILD_ENV
from mainframe.memory.capture import write_capture
from mainframe.memory.frontmatter import split
from mainframe.memory.lanes import ADHOC_PROJECT, OVERFLOW, SAFE_NAME_RE, Lanes
from mainframe.service.events import EventStore

CAPTURED_BY = "hook"
LOG_NAME = "hook.log"
HEAD_BYTES = 1024 * 1024        # of an oversize segment: the task is at the head, the outcome at the tail
SCAN_BYTES = 4 * 1024 * 1024    # backward-scan block when looking for the segment's start
# A record's own keys. Inside a JSON string the quotes would be escaped, so
# neither matches quoted transcript text; every hit is still parsed and checked.
_BOUNDARY = rb'"subtype"\s*:\s*"compact_boundary"'
_SKIPPED_FLAGS = ("isSidechain", "isCompactSummary", "isMeta", "isVisibleInTranscriptOnly")
_MAX_USER_TURNS = 12
_MAX_FILES = 20
_OUTCOME_CHARS = 4000
_COMPLETED = ("end_turn", "stop_sequence")          # a message's stop_reason when its turn ended
_EDITS = {"Edit": "file_path", "MultiEdit": "file_path", "Write": "file_path", "NotebookEdit": "notebook_path"}

# Harness wrappers that are not user intent. NOT bare "caveat:" -- a real
# prompt may start "Caveat:".
_NOISE_PREFIXES = ("<local-command", "<command-", "<bash-", "<system-reminder",
                   "<user-prompt-submit-hook", "<post-tool-use", "[request interrupted by user")


def _is_capture_tool(name) -> bool:
    """The Mainframe MCP `capture` tool under any host's server prefix (`mcp__mainframe__capture`)."""
    return "mainframe" in name and name.endswith("capture")


def _captured(block: dict) -> bool:
    """A capture tool_result that reports a written capture. A failure is
    either `is_error` or, for a refused argument, an `{"error": ...}` result."""
    content = block.get("content")
    parts = [content] if isinstance(content, str) else \
            [b.get("text") for b in content or [] if isinstance(b, dict) and isinstance(b.get("text"), str)]
    return not block.get("is_error") and any('"capture_id"' in p for p in parts)


def _segment_state() -> dict:
    """What a segment accumulates. An agent's own capture covers everything
    before it, so a successful one starts this over."""
    return {"users": [], "prompts": 0, "tool_uses": 0, "files": [], "texts": {},
            "latest": [], "outcome": [], "outcome_message": None, "unfinished": False}


def _accounted_for(rec, through) -> bool:
    return isinstance(rec, dict) and (
        (rec.get("type") == "system" and rec.get("subtype") == "compact_boundary") or rec.get("uuid") in through)


def segment_start(f, size: int, through=frozenset()) -> int:
    """The offset just past the last record already accounted for: a
    compact_boundary record, or one whose `uuid` is in `through`. 0 when there
    is none. Scans backwards in blocks; a block that is all one line is carried
    into the next, so a hit is always parsed as a whole line."""
    alternatives = [_BOUNDARY] + [rb'"uuid"\s*:\s*"' + re.escape(u.encode()) + rb'"' for u in through]
    needle = re.compile(b"|".join(alternatives))
    pos, carry = size, b""
    while pos > 0:
        lo = max(0, pos - SCAN_BYTES)
        f.seek(lo)
        buf = f.read(pos - lo) + carry
        first = buf.find(b"\n") if lo else -1    # buf[:first + 1] may be a torn line
        if lo and first == -1:
            pos, carry = lo, buf
            continue
        for hit in reversed([m.start() for m in needle.finditer(buf, first + 1)]):
            start, end = buf.rfind(b"\n", 0, hit) + 1, buf.find(b"\n", hit)
            end = len(buf) if end == -1 else end
            try:
                rec = json.loads(buf[start:end])
            except ValueError:
                continue
            if _accounted_for(rec, through):
                return min(lo + end + 1, size)
        pos, carry = lo, buf[:first + 1]
    return 0


def read_transcript(path, cap: int, through=frozenset()) -> tuple[list[str], bool]:
    """The segment's lines (see `segment_start`). `bounded` is True when the
    segment was larger than `cap` and only its first HEAD_BYTES and the tail
    that fits were read -- the counters are then unknown, and the gate fails
    open."""
    p = Path(path)
    size = p.stat().st_size
    with p.open("rb") as f:
        start = segment_start(f, size, through)
        f.seek(start)
        if size - start <= cap:
            data, bounded = f.read(), False
        else:
            head_n = min(HEAD_BYTES, cap // 2)
            head = f.read(head_n)
            f.seek(size - (cap - head_n))
            tail = f.read()
            data, bounded = head[:head.rfind(b"\n") + 1] + tail[tail.find(b"\n") + 1:], True
    return data.decode("utf-8-sig", errors="replace").splitlines(), bounded


def parse(lines) -> dict:
    """The main thread's segment. A user message counts as a prompt once when
    it has a non-noise text block; an assistant message counts once when it
    calls a tool. Harness records are not prompts: the summary a compaction
    leaves (the previous segment's), meta and transcript-only records; nor is a
    sidechain (a subagent's) work this segment's.

    `outcome` is all the text of the latest assistant message whose turn
    completed; `unfinished` says the agent went on working after it. Files are
    the ones edited, from the edit tools' own inputs. A successful capture by
    the agent restarts the segment after it. `through` is the uuid of the
    segment's last record, where the next capture of this session starts."""
    s = {"session_id": "", "cwd": "", "git_branch": "", "agent_captured": False, "through": "",
         **_segment_state()}
    capture_calls = set()
    for line in lines:
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        s["through"] = str(obj.get("uuid") or s["through"])
        if obj.get("type") not in ("user", "assistant") or any(obj.get(flag) for flag in _SKIPPED_FLAGS):
            continue
        for key, src in (("session_id", "sessionId"), ("cwd", "cwd"), ("git_branch", "gitBranch")):
            s[key] = s[key] or str(obj.get(src) or "")
        message = obj.get("message") or {}
        content = message.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        blocks = [b for b in blocks if isinstance(b, dict)]
        texts = [b["text"].strip() for b in blocks
                 if b.get("type") == "text" and isinstance(b.get("text"), str) and b["text"].strip()]
        if obj["type"] == "user":
            if any(b.get("type") == "tool_result" and b.get("tool_use_id") in capture_calls and _captured(b)
                   for b in blocks):
                s.update(_segment_state(), agent_captured=True)
                continue
            texts = [t for t in texts if not t.lower().startswith(_NOISE_PREFIXES)]
            s["prompts"] += bool(texts)
            s["users"].extend(texts[:max(0, _MAX_USER_TURNS - len(s["users"]))])
            continue
        uses = [b for b in blocks if b.get("type") == "tool_use"]
        s["tool_uses"] += bool(uses)
        for b in uses:
            name, args = str(b.get("name", "")), b.get("input") or {}
            # Only a session capture covers the segment; a decision or note saves one fact.
            if _is_capture_tool(name) and (isinstance(args, dict) and args.get("kind") or "session") == "session":
                capture_calls.add(b.get("id"))
            path = args.get(_EDITS.get(name, ""), "") if isinstance(args, dict) else ""
            if isinstance(path, str) and path and path not in s["files"] and len(s["files"]) < _MAX_FILES:
                s["files"].append(path)
        # A message's blocks arrive as separate records, not always adjacent,
        # each carrying the message's id and final stop_reason.
        mid = message.get("id") or obj.get("uuid")
        own = s["texts"].setdefault(mid, [])
        own.extend(texts)
        s["latest"] = list(own) or s["latest"]
        if message.get("stop_reason") in _COMPLETED and own:
            s.update(outcome=list(own), outcome_message=mid, unfinished=False)
        elif mid != s["outcome_message"]:
            s["unfinished"] = True
    return s


def _bounded(text: str, limit: int = _OUTCOME_CHARS) -> str:
    """`text`, cut at the last paragraph (else line) break that keeps it within `limit`."""
    if len(text) <= limit:
        return text
    for sep in ("\n\n", "\n"):
        cut = text.rfind(sep, limit // 2, limit)
        if cut != -1:
            break
    else:
        cut = limit
    return text[:cut].rstrip() + "\n\n[...]"


def extract(parsed: dict) -> tuple[str, str]:
    """(title, markdown sections). The title is the segment's first prompt,
    else the first line of its outcome."""
    users, outcome = parsed["users"], "\n\n".join(parsed["outcome"] or parsed["latest"])
    sections = []
    summary = [f"Task: {users[0][:600]}"] if users else []
    if outcome:
        label = ("Outcome" if parsed["outcome"] and not parsed["unfinished"] else
                 "Outcome (last completed response; segment unfinished)" if parsed["outcome"] else
                 "Outcome (segment unfinished)")
        summary.append(f"{label}: {_bounded(outcome)}")
    if summary:
        sections.append("## Summary\n" + "\n\n".join(summary))
    if parsed["files"]:
        sections.append("## Files touched\n" + "\n".join(f"- {f}" for f in parsed["files"]))
    first = users[0] if users else outcome
    title = first.splitlines()[0].strip()[:80] if first.strip() else ""
    return title or "session", "\n\n".join(sections)


def project_for(cwd: str, lanes: Lanes) -> str:
    """The repo under `repos_dir` that `cwd` is in, else the out-of-repo lane."""
    try:
        rel = Path(os.path.realpath(cwd)).relative_to(os.path.realpath(lanes.repos_dir))
    except ValueError:
        return ADHOC_PROJECT
    name = rel.parts[0] if rel.parts else ""
    return name if SAFE_NAME_RE.match(name) else ADHOC_PROJECT


def _captured_through(lanes: Lanes, sid8: str) -> frozenset:
    """Where earlier captures of this session ended: their `through` uuids,
    from the lane and overflow alike. An 8-character id shared by another
    session only adds uuids its transcript does not contain."""
    if not sid8:
        return frozenset()
    root = lanes.mainframe_dir / "captures"
    files = [*root.glob(f"*/*-{sid8}-*.md"), *root.glob(f"*/{OVERFLOW}/*-{sid8}-*.md")]
    return frozenset(filter(None, (split(p.read_text(encoding="utf-8", errors="replace"))[0].get("through")
                                   for p in files)))


def _event_reason(event: dict) -> str:
    """SessionEnd says why the session ended; PreCompact says what compacted it."""
    if event.get("hook_event_name") == "PreCompact":
        return f"pre-compact:{event.get('trigger') or 'unknown'}"
    return str(event.get("reason") or "")


def capture_segment(config: dict, event: dict, now: datetime | None = None) -> dict:
    """Gate and act for one hook event; the decision is the return value.
    Raises only on a bug -- `main` is the never-raise boundary."""
    cap, lanes, now = config["capture"], Lanes(config), now or datetime.now()
    sid = re.sub(r"[^A-Za-z0-9-]", "", str(event.get("session_id") or ""))
    out = {"decision": "skip", "project": "", "session_id": sid[:8]}
    if os.environ.get(CHILD_ENV):
        return dict(out, reason="distiller run")
    transcript = str(event.get("transcript_path") or "")
    if not transcript or not Path(transcript).is_file():
        return dict(out, reason="no transcript")
    sid8 = sid[:8]

    def read() -> tuple[dict, bool]:
        lines, bounded = read_transcript(transcript, int(cap["max_transcript_bytes"]), _captured_through(lanes, sid8))
        return parse(lines), bounded
    # An event that carries its cwd names the project before the transcript is
    # read, so an excluded project's transcript is never loaded.
    cwd = str(event.get("cwd") or "")
    loaded = None if cwd else read()
    cwd = cwd or str(loaded[0]["cwd"])
    out["project"] = project = project_for(cwd, lanes) if cwd else ADHOC_PROJECT
    # The gate, in spec order; the first hit decides.
    if any(fnmatchcase(project, g) for g in cap.get("exclude_projects") or []):
        return dict(out, reason="excluded project")
    parsed, bounded = loaded or read()
    out["session_id"] = sid8 = sid8 or parsed["session_id"][:8]
    title, body = extract(parsed)
    bar = 2 if event.get("reason") == "prompt_input_exit" else int(cap["min_prompts"])
    if not bounded and parsed["prompts"] < bar and not parsed["tool_uses"]:
        covered = parsed["agent_captured"] and not parsed["prompts"]
        return dict(out, reason="the agent captured this segment itself" if covered
                    else f"low signal: {parsed['prompts']} prompts, no tool use")
    if not body.strip():
        return dict(out, reason="nothing extractable")
    today = now.strftime("%Y-%m-%d")
    full = sum(1 for _ in lanes.capture_dir(project).glob(f"{today}-*.md")) >= int(cap["daily_cap"])
    # At the daily cap the capture goes to overflow/ (neither indexed nor
    # pending), never dropped: `write_capture` asks its first argument only
    # for the directory.
    target = SimpleNamespace(capture_dir=lanes.overflow_dir) if full else lanes
    path = write_capture(target, body, title, project, session_id=sid8, captured_by=CAPTURED_BY,
                         cwd=cwd, branch=parsed["git_branch"], reason=_event_reason(event),
                         through=parsed["through"], now=now)
    EventStore(lanes.mainframe_dir / "events.db").emit(
        "capture.written", project=project, path=str(path), captured_by=CAPTURED_BY,
        **({"overflow": True} if full else {}))
    return dict(out, decision="overflow" if full else "written", path=str(path))


def _log(mainframe_dir: Path, hook: str, line: str) -> None:
    try:
        mainframe_dir.mkdir(parents=True, exist_ok=True)
        with (mainframe_dir / LOG_NAME).open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {hook} {line}\n")
    except OSError:
        pass


def main(config: dict | None = None, stdin=None, now: datetime | None = None, hook: str = "session-end") -> int:
    """The hook process: one decision line in hook.log, exit 0 whatever happened."""
    mainframe_dir = Path(DEFAULTS["paths"]["mainframe_dir"])
    try:
        config = config or load_config()
        mainframe_dir = Path(config["paths"]["mainframe_dir"])
        raw = (stdin or sys.stdin).read()
        event = json.loads(raw) if raw.strip() else {}
        r = capture_segment(config, event if isinstance(event, dict) else {}, now=now)
        line = (f"{r['decision']} project={r['project'] or '-'} session={r['session_id'] or '-'}: "
                f"{r.get('path') or r.get('reason')}")
    except Exception as e:
        line = f"error {type(e).__name__}: {e}"
    _log(mainframe_dir, hook, line)
    return 0
