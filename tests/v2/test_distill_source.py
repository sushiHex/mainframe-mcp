"""Finding compaction summaries in Claude Code transcripts: only allowlisted
projects are opened, only the main thread counts, and only complete records
are consumed, so an append in progress is read on the next pass."""
import json
import os
import sys
import tracemalloc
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
    found, cursor = source.read_summaries(p)
    assert [(s.uuid, s.text) for s in found] == [("u1", "first"), ("u2", "second\npart")]
    assert cursor.offset == p.stat().st_size and cursor.seen == {"u1", "u2"}


def test_a_partial_last_record_is_left_for_the_next_pass(tmp_path):
    p = write(tmp_path / "s.jsonl", [summary("u1", "first")], tail=summary("u2", "second")[:25])
    found, cursor = source.read_summaries(p)
    assert [s.uuid for s in found] == ["u1"]
    assert cursor.offset == len((summary("u1", "first") + "\n").encode("utf-8"))
    write(p, [summary("u1", "first"), summary("u2", "second")])
    again, end = source.read_summaries(p, cursor)
    assert [s.uuid for s in again] == ["u2"] and end.offset == p.stat().st_size


def test_cursor_at_starts_at_the_next_record_boundary(tmp_path):
    p = write(tmp_path / "s.jsonl", [rec(type="user", uuid="x0"), summary("u1", "first"), summary("u2", "second")])
    lines = p.read_bytes().split(b"\n")
    first = len(lines[0]) + 1
    assert source.cursor_at(p, first).offset == first                     # on a boundary: kept
    mid = source.cursor_at(p, first + 3)                                   # inside u1's record: past it
    assert mid.offset == first + len(lines[1]) + 1
    assert [s.uuid for s in source.read_summaries(p, mid)[0]] == ["u2"]
    assert source.cursor_at(p, 0).offset == 0 and source.cursor_at(p, 10 ** 9).offset == p.stat().st_size


def test_a_shrunk_transcript_is_reported_never_read_as_empty(tmp_path):
    p = write(tmp_path / "s.jsonl", [summary("u1", "first"), summary("u2", "second")])
    _, cursor = source.read_summaries(p)
    write(p, [summary("u1", "first")])
    with pytest.raises(source.TranscriptChanged):
        source.read_summaries(p, cursor)


def test_a_replaced_start_is_reported_even_beyond_the_tail_window(tmp_path):
    """u1 swapped for an equal-length u2, a long common record after it, more
    appended: the 4 KiB before the offset match, the start does not."""
    common = rec(type="assistant", uuid="c", message={"content": "x" * 6000})
    p = write(tmp_path / "s.jsonl", [summary("u1", "first"), common])
    _, cursor = source.read_summaries(p)
    write(p, [summary("u2", "first"), common, summary("u3", "third")])
    with pytest.raises(source.TranscriptChanged):
        source.read_summaries(p, cursor)


def test_a_replaced_transcript_is_reported_even_when_it_is_longer(tmp_path):
    """Same generic first record, more bytes: only the consumed bytes tell."""
    head = rec(type="permission-mode", mode="default")
    p = write(tmp_path / "s.jsonl", [head, summary("u1", "first")])
    _, cursor = source.read_summaries(p)
    write(p, [head, summary("u2", "other"), summary("u3", "another session, longer")])
    with pytest.raises(source.TranscriptChanged):
        source.read_summaries(p, cursor)


def test_each_summary_carries_the_cursor_just_past_its_record(tmp_path):
    """A checkpoint resumes exactly as if the read had stopped there: the next
    read yields what follows, and nothing before it."""
    p = write(tmp_path / "s.jsonl", [rec(type="user", uuid="x0", message={"content": "hi"}),
                                     summary("u1", "first"), rec(type="assistant", uuid="x1"),
                                     summary("u2", "second"), rec(type="assistant", uuid="x2")],
              tail=summary("u3", "third")[:20])
    start = source.Cursor(seen=frozenset({"old"}))
    pairs, final = source.checkpoints(p, start)
    assert [s.uuid for s, _ in pairs] == ["u1", "u2"]
    data = p.read_bytes()
    for (s, c), end in zip(pairs, (summary("u1", "first"), summary("u2", "second"))):
        assert c.offset == data.index(end.encode("utf-8")) + len(end) + 1
    first, second = pairs[0][1], pairs[1][1]
    assert first.seen == {"old", "u1"} and second.seen == {"old", "u1", "u2"}
    with open(p, "rb") as f:
        assert (first.head, first.tail) == source._edges(f, first.offset)
    assert [s.uuid for s in source.read_summaries(p, first)[0]] == ["u2"]
    assert source.read_summaries(p, second)[0] == []
    assert final.offset == len(data) - 20 and final.seen == second.seen     # trailing records still consumed
    assert source.read_summaries(p, start) == ([s for s, _ in pairs], final)


def test_a_checkpoint_fingerprints_the_bytes_it_consumed(tmp_path, monkeypatch):
    """An in-place rewrite just after the read must not bind the old text to
    the new bytes' fingerprint: the next read reports the change."""
    p = write(tmp_path / "s.jsonl", [summary("u1", "the original text")])
    rewritten = []

    def rewrite():
        if not rewritten:
            rewritten.append(True)
            with open(p, "r+b") as f:                     # same length, another text
                f.write(p.read_bytes().replace(b"original", b"replaced"))
    real = source._edges
    monkeypatch.setattr(source, "_edges", lambda f, off: (rewrite(), real(f, off))[1])
    pairs, final = source.checkpoints(p)
    rewrite()
    monkeypatch.undo()
    assert pairs[0][0].text == "the original text"
    for cursor in (pairs[0][1], final):
        with pytest.raises(source.TranscriptChanged):
            source.checkpoints(p, cursor)


def test_malformed_and_unrelated_lines_are_skipped(tmp_path):
    p = write(tmp_path / "s.jsonl", [
        "not json", '{"isCompactSummary": "yes"',
        rec(type="user", isCompactSummary=True, uuid="m1", message="unexpected"),
        rec(type="user", isCompactSummary=True, uuid="m2", message={"content": [{"type": "text", "text": None}]}),
        rec(type="user", isCompactSummary=True, uuid="m3", message={"content": {"not": "a list"}}),
        summary("u1", "kept"),
        rec(isCompactSummary=False, uuid="no", message={"content": "x"})])
    assert [s.uuid for s in source.read_summaries(p)[0]] == ["u1"]


def test_a_summary_already_seen_is_never_yielded_again_across_reads(tmp_path):
    p = write(tmp_path / "s.jsonl", [summary("u1", "first"), summary("u1", "first"), summary("u2", "second")])
    found, cursor = source.read_summaries(p)
    assert [s.uuid for s in found] == ["u1", "u2"]
    write(p, [summary("u1", "first"), summary("u1", "first"), summary("u2", "second"), summary("u1", "first")])
    again, _ = source.read_summaries(p, cursor)
    assert again == []


def session(directory: Path, name: str, cwd: str):
    return write(directory / name, [rec(type="permission-mode", mode="default"),
                                    rec(type="user", uuid="x", cwd=cwd, message={"content": "hi"}),
                                    summary("u1", "x", cwd=cwd)])


def test_only_allowlisted_projects_map_to_transcript_dirs(tmp_path):
    projects = tmp_path / "projects"
    for d, cwd in (("C--repos-alpha", "C:\\repos\\alpha"), ("C--repos-beta", "C:\\repos\\beta"),
                   ("C--repos-gamma", "C:\\repos\\gamma"), ("C--repos-alpha-tools", "C:\\repos\\alpha-tools")):
        (projects / d).mkdir(parents=True)
        session(projects / d, "s1.jsonl", cwd)
    (projects / "C--repos-alpha" / "s1").mkdir()                    # a session's subagent dir: not a transcript
    write(projects / "C--repos-alpha" / "s1" / "agent.jsonl", [summary("u2", "y")])
    dirs = source.transcripts(projects, {"alpha": "C:\\repos\\alpha", "beta": "C:/repos/beta/", "none": "C:/x"})
    assert {k: [p.name for p in v] for k, v in dirs.items()} == \
        {"alpha": ["s1.jsonl"], "beta": ["s1.jsonl"], "none": []}       # an unmatched project is visible


def test_a_project_is_matched_by_the_filesystems_own_case_rule(tmp_path):
    """Claude Code records either case of a Windows drive letter; elsewhere
    the two spellings are two paths."""
    d = tmp_path / "projects" / "c--repos-beta"
    d.mkdir(parents=True)
    session(d, "s1.jsonl", "c:\\repos\\beta")
    found = source.transcripts(tmp_path / "projects", {"beta": "C:/repos/beta"})["beta"]
    assert [p.name for p in found] == (["s1.jsonl"] if os.name == "nt" else [])


def test_each_transcript_goes_to_the_project_its_own_cwd_names(tmp_path):
    """C:/repos/a-b and C:/repos/a_b share one encoded directory."""
    d = tmp_path / "projects" / "C--repos-a-b"
    d.mkdir(parents=True)
    session(d, "mine.jsonl", "C:\\repos\\a-b")
    session(d, "theirs.jsonl", "C:\\repos\\a_b")
    write(d / "nocwd.jsonl", [summary("u1", "x")])
    late = d / "late.jsonl"                                           # the cwd sits past a long first record
    late.write_bytes((rec(type="user", uuid="x", message={"content": "y" * 300_000}, cwd="C:\\repos\\a-b")
                      + "\n").encode("utf-8"))
    only = source.transcripts(tmp_path / "projects", {"a-b": "C:/repos/a-b"})
    assert [p.name for p in only["a-b"]] == ["late.jsonl", "mine.jsonl"]
    both = source.transcripts(tmp_path / "projects", {"a-b": "C:/repos/a-b", "a_b": "C:/repos/a_b"})
    assert {k: [p.name for p in v] for k, v in both.items()} == \
        {"a-b": ["late.jsonl", "mine.jsonl"], "a_b": ["theirs.jsonl"]}


def test_only_a_top_level_cwd_names_the_session(tmp_path):
    """A tool result can carry another path's cwd; the record's own field counts."""
    d = tmp_path / "projects" / "C--repos-a-b"
    d.mkdir(parents=True)
    (d / "nested.jsonl").write_bytes(b'{"toolUseResult":{"cwd":"C:/repos/a-b"},"cwd":"C:/repos/a_b"}\n')
    (d / "spaced.jsonl").write_bytes(b'{"type": "user", "cwd": "C:/repos/a-b"}\n')
    dirs = source.transcripts(tmp_path / "projects", {"a-b": "C:/repos/a-b", "a_b": "C:/repos/a_b"})
    assert {k: [p.name for p in v] for k, v in dirs.items()} == {"a-b": ["spaced.jsonl"], "a_b": ["nested.jsonl"]}


def test_an_oversized_first_record_is_never_loaded_whole(tmp_path, monkeypatch):
    """The budget bounds the bytes held, not only the records parsed."""
    monkeypatch.setattr(source, "_HEAD", 64 * 1024)
    p = tmp_path / "big.jsonl"
    p.write_bytes(b'{"pad": "' + b"x" * (50 * source._HEAD) + b'"}\n{"cwd": "C:/repos/a"}\n')
    tracemalloc.start()
    try:
        assert source.cwd_of(p) == ""
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * source._HEAD


def test_an_unreadable_transcript_is_skipped_not_fatal(tmp_path, monkeypatch):
    d = tmp_path / "projects" / "C--repos-a"
    d.mkdir(parents=True)
    session(d, "locked.jsonl", "C:\\repos\\a")
    session(d, "open.jsonl", "C:\\repos\\a")
    real = open

    def sharing_violation(path, *a, **kw):
        if str(path).endswith("locked.jsonl"):
            raise PermissionError(13, "sharing violation")
        return real(path, *a, **kw)
    monkeypatch.setattr("builtins.open", sharing_violation)
    assert [p.name for p in source.transcripts(tmp_path / "projects", {"a": "C:/repos/a"})["a"]] == ["open.jsonl"]


def test_a_linked_project_directory_is_not_followed(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    session(target, "s.jsonl", "C:\\repos\\a")
    projects = tmp_path / "projects"
    projects.mkdir()
    link = projects / "C--repos-a"
    try:
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    except OSError as e:
        pytest.skip(f"cannot create a link here: {e}")
    assert source.transcripts(projects, {"a": "C:/repos/a"}) == {"a": []}


DEEP = "[" * 100000 + "]" * 100000           # past the parser's depth: RecursionError, not ValueError


def test_a_record_nested_past_the_parsers_depth_is_skipped_like_any_unparsable_one(tmp_path):
    p = write(tmp_path / "s.jsonl", [
        '{"cwd": "C:/deep", "x": ' + DEEP + '}',
        rec(type="user", cwd="C:/work/alpha", uuid="c0"),
        '{"isCompactSummary": true, "uuid": "d1", "x": ' + DEEP + '}',
        summary("u1", "first"),
    ])
    assert source.cwd_of(p) == "C:/work/alpha"
    found, cursor = source.read_summaries(p)
    assert [s.uuid for s in found] == ["u1"] and cursor.offset == p.stat().st_size
