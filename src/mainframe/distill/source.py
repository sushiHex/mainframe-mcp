"""Compaction summaries, read from Claude Code's transcripts.

Claude Code keeps one JSONL transcript per session under
`~/.claude/projects/<encoded cwd>/<session id>.jsonl`. Each compaction appends
a main-thread `isCompactSummary` record with its own uuid. Transcripts reach
gigabytes and are appended to while they are read, so reading is incremental
from a `Cursor`, and only complete, newline-terminated records are consumed: a
record still being written is read on the next pass.

Only allowlisted projects are opened. The directory name encodes the session's
cwd lossily (every non-alphanumeric becomes '-'), so two paths can share a
directory: each transcript belongs to the project its own recorded cwd names.
"""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

_MARK = b"isCompactSummary"
_EDGE = 4096                        # bytes at the start and before the offset that fingerprint what was consumed
_HEAD = 8 * 1024 * 1024             # how far into a transcript its cwd is looked for


class TranscriptChanged(Exception):
    """The bytes already consumed are not there any more: the transcript was
    truncated or replaced. Never read as 'no new summaries'."""


@dataclass(frozen=True)
class Summary:
    uuid: str
    timestamp: str
    text: str


@dataclass(frozen=True)
class Cursor:
    """How far a transcript has been read: the offset just past the last
    complete record, fingerprints of the consumed bytes' first and last 4 KiB,
    and the uuids of the summaries already yielded. Persist it together with
    the state it produced. Claude Code only appends, so an edit strictly between
    the two fingerprinted ends is the one change that goes unseen."""
    offset: int = 0
    head: str = ""
    tail: str = ""
    seen: frozenset = frozenset()


def _path(p) -> str:
    return str(p).replace("\\", "/").rstrip("/")


def encode(path) -> str:
    """Claude Code's project directory name for a cwd."""
    return re.sub(r"[^A-Za-z0-9]", "-", _path(path))


def cwd_of(path) -> str:
    """The session's working directory: the first record's own top-level
    `cwd` (never one nested in a tool result), within the first 8 MiB; "" if
    none. Never more than that is read, even inside one oversized record."""
    read = 0
    with open(path, "rb") as f:
        while read < _HEAD:
            line = f.readline(_HEAD - read)
            read += len(line)
            if not line.endswith(b"\n"):
                break
            if b'"cwd"' not in line:
                continue
            try:
                cwd = json.loads(line).get("cwd")
            except (ValueError, AttributeError):
                continue
            if isinstance(cwd, str) and cwd:
                return cwd
    return ""


def transcripts(projects_dir, project_paths: dict) -> dict[str, list[Path]]:
    """{project: its main-thread transcripts} for every given project; a
    project with none maps to [] so it can be reported. Linked directories
    and files are not followed, and a transcript that cannot be opened now is
    skipped, to be found on the next pass."""
    by_dir: dict[str, dict[str, str]] = {}
    for name, path in project_paths.items():
        by_dir.setdefault(encode(path).casefold(), {})[_path(path).casefold()] = name
    out: dict[str, list[Path]] = {name: [] for name in project_paths}
    root = Path(projects_dir)
    if not root.is_dir():
        return out
    real_root = root.resolve()
    for d in sorted(root.iterdir()):
        owners = by_dir.get(d.name.casefold())
        if not owners or not d.is_dir() or d.resolve() != real_root / d.name:
            continue
        for p in sorted(d.glob("*.jsonl")):
            if not p.is_file() or p.resolve() != real_root / d.name / p.name:
                continue
            try:
                name = owners.get(_path(cwd_of(p)).casefold())
            except OSError:
                continue
            if name:
                out[name].append(p)
    return out


def _fingerprint(f, start: int, end: int) -> str:
    f.seek(start)
    return hashlib.sha256(f.read(end - start)).hexdigest()[:16]


def _edges(f, offset: int) -> tuple[str, str]:
    return _fingerprint(f, 0, min(offset, _EDGE)), _fingerprint(f, max(0, offset - _EDGE), offset)


def _text(rec: dict) -> str:
    message = rec.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        return "\n".join(b["text"] for b in content
                         if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
    return content if isinstance(content, str) else ""


def cursor_at(path, offset: int) -> Cursor:
    """A cursor that has consumed everything before the first record boundary
    at or after `offset`: a record cut by the offset counts as consumed."""
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        offset = min(offset, size)
        if offset:
            f.seek(offset - 1)
            if f.read(1) != b"\n":
                f.readline()
                offset = f.tell()
        return Cursor(offset, *_edges(f, offset))


def read_summaries(path, cursor: Cursor = Cursor()) -> tuple[list[Summary], Cursor]:
    """Main-thread summaries after `cursor`, none it has already seen, and the
    cursor after them. Raises TranscriptChanged if the bytes the cursor
    consumed changed, and lets an OSError (a sharing violation on Windows)
    propagate, so the caller retries without advancing."""
    pairs, final = checkpoints(path, cursor)
    return [s for s, _ in pairs], final


def checkpoints(path, cursor: Cursor = Cursor()) -> tuple[list[tuple[Summary, Cursor]], Cursor]:
    """As `read_summaries`, with each summary paired with the cursor just past
    its own record: the point to resume from once that summary, and nothing
    after it, has been applied."""
    found, ends, seen, offset = [], [], set(cursor.seen), cursor.offset
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        if offset and (size < offset or _edges(f, offset) != (cursor.head, cursor.tail)):
            raise TranscriptChanged(f"{path}: the {offset} bytes already consumed changed")
        f.seek(offset)
        for line in f:
            if not line.endswith(b"\n"):
                break
            offset += len(line)
            if _MARK not in line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("isCompactSummary") is not True or rec.get("isSidechain"):
                continue
            text, uuid = _text(rec), str(rec.get("uuid") or "")
            if uuid and uuid not in seen and text.strip():
                seen.add(uuid)
                found.append(Summary(uuid, str(rec.get("timestamp") or ""), text))
                ends.append((offset, frozenset(seen)))
        # Fingerprinted after the loop: seeking inside `for line in f` would
        # break its read-ahead. Consumed bytes are never rewritten by an append.
        pairs = [(s, Cursor(end, *_edges(f, end), done)) for s, (end, done) in zip(found, ends)]
        return pairs, Cursor(offset, *_edges(f, offset), frozenset(seen))
