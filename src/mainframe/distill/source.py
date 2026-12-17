"""Compaction summaries, read from Claude Code's transcripts.

Claude Code keeps one JSONL transcript per session under
`~/.claude/projects/<encoded cwd>/<session id>.jsonl`. Each compaction appends
a main-thread `isCompactSummary` record with its own uuid. Transcripts reach
gigabytes and are appended to while they are read, so reading is incremental
from a byte offset, and only complete, newline-terminated records are
consumed: a record still being written is read on the next pass.

Only allowlisted projects are opened. The directory name encodes the session's
cwd lossily (every non-alphanumeric becomes '-'), so a project is matched by
its encoded path, exactly, and two projects that encode alike are both refused
rather than guessed between.
"""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

_MARK = b"isCompactSummary"


class TranscriptChanged(Exception):
    """The transcript is shorter than what was already consumed: it was
    truncated or replaced. Never read as 'no new summaries'."""


@dataclass(frozen=True)
class Summary:
    uuid: str
    timestamp: str
    text: str


def encode(path) -> str:
    """Claude Code's project directory name for a cwd."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(path))


def _same_path(a, b) -> bool:
    def norm(p):
        return str(p).replace("\\", "/").rstrip("/").casefold()
    return norm(a) == norm(b)


def cwd_of(path, head_bytes: int = 256 * 1024) -> str:
    """The session's working directory, from the first record that names one
    near the start of the transcript; "" if none does."""
    with open(path, "rb") as f:
        head = f.read(head_bytes)
    for line in head.split(b"\n")[:-1]:
        if b'"cwd"' in line:
            try:
                cwd = json.loads(line).get("cwd")
            except (ValueError, AttributeError):
                continue
            if isinstance(cwd, str) and cwd:
                return cwd
    return ""


def transcripts(projects_dir, project_paths: dict) -> dict[str, list[Path]]:
    """{project: its main-thread transcripts}, for the given projects only.

    The directory name is a lossy encoding, so a different path can share a
    project's directory: each transcript's own recorded cwd must be the
    project's path, or it is not that project's. Linked directories are not
    followed."""
    names: dict[str, list[str]] = {}
    for name, path in project_paths.items():
        names.setdefault(encode(path).casefold(), []).append(name)
    out = {}
    root = Path(projects_dir)
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        owners = names.get(d.name.casefold(), [])
        if len(owners) != 1 or not d.is_dir() or d.is_symlink() or getattr(d, "is_junction", lambda: False)():
            continue
        name = owners[0]
        out[name] = [p for p in sorted(d.glob("*.jsonl"))
                     if p.is_file() and _same_path(cwd_of(p), project_paths[name])]
    return out


def identity(path) -> str:
    """A transcript only grows, so its first record names it: if this changes,
    the file was replaced."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.readline()).hexdigest()[:16]


def _text(content) -> str:
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return str(content or "")


def read_summaries(path, offset: int = 0) -> tuple[list[Summary], int]:
    """Main-thread summaries after `offset`, and the offset just past the last
    complete record. Raises TranscriptChanged if the file is shorter than
    `offset`, and lets an OSError (a sharing violation on Windows) propagate,
    so the caller retries without advancing."""
    found, seen = [], set()
    with open(path, "rb") as f:
        f.seek(0, 2)
        if f.tell() < offset:
            raise TranscriptChanged(f"{path}: {f.tell()} bytes, {offset} already consumed")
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
            text = _text((rec.get("message") or {}).get("content"))
            uuid = str(rec.get("uuid") or "")
            if uuid and uuid not in seen and text.strip():
                seen.add(uuid)
                found.append(Summary(uuid, str(rec.get("timestamp") or ""), text))
    return found, offset
