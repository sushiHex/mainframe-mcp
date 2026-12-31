"""The publication check reads Git history, including deleted private files."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_public_paths.py"


def _git(repo, *args):
    return subprocess.check_output(["git", "-c", "user.name=Audit fixture",
                                    "-c", "user.email=audit@example.invalid",
                                    "-c", "commit.gpgsign=false", *args], cwd=repo)


def _commit(repo, *paths, data=b"synthetic fixture\n"):
    for path in paths:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    _git(repo, "add", "--", *paths)
    _git(repo, "commit", "-qm", "Fixture: add synthetic content")


@pytest.fixture
def audit_repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _commit(tmp_path, "README.md")
    spec = importlib.util.spec_from_file_location("public_audit", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tmp_path, module.audit


def test_public_text_and_templates_are_allowed(audit_repo):
    repo, audit = audit_repo
    _commit(repo, "eval/results.template.md")
    _commit(repo, "tests/test_capture.py")
    assert audit(repo) == []


def test_private_paths_block_publication(audit_repo):
    repo, audit = audit_repo
    paths = ["research/notes.md", "eval/results.md", "eval/test_queries.json", "eval/sessions/run.md",
             "docs/superpowers/plan.md", "config.json", ".env", "nested/.env.local", "state/events.db"]
    _commit(repo, *paths)
    findings = audit(repo)
    assert [p for p in paths if not any(repr(p) in f for f in findings)] == [], findings


def test_deleted_private_file_remains_a_publication_failure(audit_repo):
    repo, audit = audit_repo
    _commit(repo, "research/notes.md")
    _git(repo, "rm", "--", "research/notes.md")
    _git(repo, "commit", "-qm", "Fixture: remove synthetic content")
    assert any("research/notes.md" in finding for finding in audit(repo))


def test_a_file_only_a_merge_commit_holds_is_found(audit_repo):
    repo, audit = audit_repo
    trunk = _git(repo, "branch", "--show-current").decode().strip()
    _git(repo, "checkout", "-qb", "side")
    _commit(repo, "side.md")
    _git(repo, "checkout", "-q", trunk)
    _commit(repo, "trunk.md")
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "side")
    _commit(repo, "research/notes.md")              # concludes the merge
    _git(repo, "rm", "-q", "--", "research/notes.md")
    _git(repo, "commit", "-qm", "Fixture: remove synthetic content")
    _git(repo, "commit", "-qm", "Fixture: change nothing", "--allow-empty")
    findings = audit(repo)
    assert len(findings) == 1 and "research/notes.md" in findings[0], findings


def test_unreviewed_binary_blocks_publication(audit_repo):
    repo, audit = audit_repo
    _commit(repo, "docs/sample.bin", data=b"\x00synthetic binary")
    assert any("docs/sample.bin" in finding and "binary" in finding for finding in audit(repo))


def test_restoring_regular_file_does_not_hide_historical_symlink(audit_repo):
    repo, audit = audit_repo
    _commit(repo, "link", data=b"target")
    oid = _git(repo, "rev-parse", "HEAD:link").decode().strip()
    for mode in ("120000", "100644"):
        _git(repo, "update-index", "--cacheinfo", f"{mode},{oid},link")
        _git(repo, "commit", "-qm", "Fixture: change entry mode")
    assert any("symlink" in finding for finding in audit(repo))


def test_shallow_history_is_refused(audit_repo):
    repo, audit = audit_repo
    target = repo / "shallow"
    _git(repo, "clone", "--quiet", "--depth=1", repo.as_uri(), str(target))
    with pytest.raises(ValueError, match="shallow"):
        audit(target)


FAKE_BATCH = """import sys
oid = sys.stdin.readline().strip()
reply = {reply!r}.replace("OID", oid)
sys.stdout.buffer.write(reply.encode())
sys.stdout.buffer.flush()
sys.stdin.read()
sys.exit({code})
"""


@pytest.mark.parametrize("reply, code", [
    ("OID blob 3\nabc\n", 1),                       # a complete reply, then a failure
    ("0" * 40 + " blob 3\nabc\n", 0),               # another object's content
    ("OID blob 3\nabcd", 0),                        # no newline where the content ends
    ("OID missing\n", 0),
])
def test_a_failing_git_process_is_never_a_pass(audit_repo, monkeypatch, reply, code):
    repo, audit = audit_repo
    main, popen = audit.__globals__["main"], subprocess.Popen

    def fake(cmd, **kwargs):
        if cmd[1] == "cat-file":
            cmd = [sys.executable, "-c", FAKE_BATCH.format(reply=reply, code=code)]
        return popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", fake)
    monkeypatch.chdir(repo)
    assert main() == 2


def test_a_listing_that_lacks_a_commit_is_never_a_pass(audit_repo, monkeypatch):
    repo, audit = audit_repo
    _commit(repo, "docs/b.md")
    popen = subprocess.Popen

    def first_commit_only(cmd, **kwargs):
        if cmd[1] == "diff-tree":
            cmd = [cmd[0], "diff-tree", *(a for a in cmd[2:] if a != "--stdin"), "HEAD~1"]
        return popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", first_commit_only)
    with pytest.raises(ValueError, match="every commit"):
        audit(repo)
