"""Finding compaction summaries in Claude Code transcripts: only allowlisted
projects are opened, only the main thread counts, and only complete records
are consumed, so an append in progress is read on the next pass."""
import json
from pathlib import Path

import pytest

from mainframe.distill import source


def rec(**fields):
    return json.dumps(fields, separators=(",", ":"))                 # compact, as Claude Code writes it


def summary(uuid, text, **top):
    return rec(type="user", isCompactSummary=True, uuid=uuid, timestamp=f"2026-12-17T10:00:0{uuid[-1]}Z",
               message={"role": "user", "content": text}, **top)


def write(path: Path, lines, tail=""):
    path.write_bytes(("".join(line + "\n" for line in lines) + tail).encode("utf-8"))   # LF, as Claude Code writes
    return path


def test_main_thread_summaries_in_order_with_text_blocks_joined(tmp_path):
    p = write(tmp_path / "s.jsonl", [
        rec(type="user", uuid="x0", message={"content": "hello"}),
        summary("u1", "first"),
        summary("s1", "a subagent's", isSidechain=True),
        rec(type="user", isCompactSummary=True, uuid="u2", timestamp="t2",
            message={"content": [{"type": "text", "text": "second"}, {"type": "text", "text": "part"}]}),
    ])
    found, offset = source.read_summaries(p)
    assert [(s.uuid, s.text) for s in found] == [("u1", "first"), ("u2", "second\npart")]
    assert offset == p.stat().st_size


def test_a_partial_last_record_is_left_for_the_next_pass(tmp_path):
    p = write(tmp_path / "s.jsonl", [summary("u1", "first")], tail=summary("u2", "second")[:25])
    found, offset = source.read_summaries(p)
    assert [s.uuid for s in found] == ["u1"]
    assert offset == len((summary("u1", "first") + "\n").encode("utf-8"))
    write(p, [summary("u1", "first"), summary("u2", "second")])
    again, end = source.read_summaries(p, offset)
    assert [s.uuid for s in again] == ["u2"] and end == p.stat().st_size


def test_a_shrunk_transcript_is_reported_never_read_as_empty(tmp_path):
    p = write(tmp_path / "s.jsonl", [summary("u1", "first")])
    with pytest.raises(source.TranscriptChanged):
        source.read_summaries(p, p.stat().st_size + 10)


def test_identity_is_the_first_record_and_changes_when_the_file_is_replaced(tmp_path):
    p = write(tmp_path / "s.jsonl", [summary("u1", "first")])
    first = source.identity(p)
    write(p, [summary("u1", "first"), summary("u2", "more")])
    assert source.identity(p) == first
    write(p, [summary("u9", "another session")])
    assert source.identity(p) != first


def test_malformed_and_unrelated_lines_are_skipped(tmp_path):
    p = write(tmp_path / "s.jsonl", ["not json", '{"isCompactSummary": "yes"', summary("u1", "kept"),
                                     rec(isCompactSummary=False, uuid="no", message={"content": "x"})])
    assert [s.uuid for s in source.read_summaries(p)[0]] == ["u1"]


def test_a_summary_repeated_in_the_file_is_yielded_once(tmp_path):
    p = write(tmp_path / "s.jsonl", [summary("u1", "first"), summary("u1", "first"), summary("u2", "second")])
    assert [s.uuid for s in source.read_summaries(p)[0]] == ["u1", "u2"]


def session(directory: Path, name: str, cwd: str):
    return write(directory / name, [rec(type="permission-mode", mode="default"),
                                    rec(type="user", uuid="x", cwd=cwd, message={"content": "hi"}),
                                    summary("u1", "x", cwd=cwd)])


def test_only_allowlisted_projects_map_to_transcript_dirs(tmp_path):
    projects = tmp_path / "projects"
    for d, cwd in (("C--repos-alpha", "C:\\repos\\alpha"), ("c--repos-beta", "c:\\repos\\beta"),
                   ("C--repos-gamma", "C:\\repos\\gamma"), ("C--repos-alpha-tools", "C:\\repos\\alpha-tools")):
        (projects / d).mkdir(parents=True)
        session(projects / d, "s1.jsonl", cwd)
    (projects / "C--repos-alpha" / "s1").mkdir()                    # a session's subagent dir: not a transcript
    write(projects / "C--repos-alpha" / "s1" / "agent.jsonl", [summary("u2", "y")])
    dirs = source.transcripts(projects, {"alpha": "C:\\repos\\alpha", "beta": "C:/repos/beta"})
    assert {k: [p.name for p in v] for k, v in dirs.items()} == {"alpha": ["s1.jsonl"], "beta": ["s1.jsonl"]}


def test_a_session_from_another_path_that_encodes_alike_is_not_read_as_the_project(tmp_path):
    """C:/repos/a_b is not allowlisted, but its sessions share a-b's directory."""
    d = tmp_path / "projects" / "C--repos-a-b"
    d.mkdir(parents=True)
    session(d, "mine.jsonl", "C:\\repos\\a-b")
    session(d, "theirs.jsonl", "C:\\repos\\a_b")
    write(d / "nocwd.jsonl", [summary("u1", "x")])
    dirs = source.transcripts(tmp_path / "projects", {"a-b": "C:/repos/a-b"})
    assert [p.name for p in dirs["a-b"]] == ["mine.jsonl"]


def test_two_projects_whose_paths_encode_alike_are_both_refused(tmp_path):
    projects = tmp_path / "projects"
    (projects / "C--repos-a-b").mkdir(parents=True)
    write(projects / "C--repos-a-b" / "s.jsonl", [summary("u1", "x")])
    assert source.transcripts(projects, {"a-b": "C:/repos/a-b", "a_b": "C:/repos/a_b"}) == {}
