"""Reject private paths and unreviewed binary content in reachable Git history.

Read-only and dependency-free. Pair with Gitleaks and the manual review in
docs/PUBLIC_AUDIT.md; this check cannot identify confidential ordinary prose.
"""

from pathlib import Path, PurePosixPath
import subprocess
import sys


PRIVATE_ROOTS = ("research/", "eval/results/", "eval/sessions/", "docs/superpowers/",
                 ".claude/", ".codex/", "captures/", ".models/", ".lancedb/", "index.lancedb/")
PRIVATE_FILES = {"eval/results.md", "eval/test_queries.json", "docs/mainframe-mcp-design.md",
                 "config.json", ".manifest.json"}
PRIVATE_SUFFIXES = {".db", ".sqlite", ".sqlite3", ".pem", ".key", ".p12", ".pfx",
                    ".safetensors", ".gguf", ".pt", ".pth"}


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=repo)


def _entries(repo: Path, commits: list[str]) -> list[tuple[str, str, str, str]]:
    """(commit, mode, object, path) of every file that a commit holds and some
    parent does not: over the whole history, every file any commit holds. One
    process, where an `ls-tree` per commit grew with the history."""
    raw = subprocess.check_output(
        ["git", "diff-tree", "--stdin", "--always", "--root", "-m", "-r", "--raw", "-z", "--no-abbrev",
         "--no-renames", "--ignore-submodules=none"],
        cwd=repo, input="".join(f"{commit}\n" for commit in commits).encode("ascii"))
    entries, listed, fields = [], set(), iter(raw.split(b"\0")[:-1])
    for field in fields:
        if not field.startswith(b":"):              # the commit that the entries after it belong to
            commit = field.decode("ascii")
            listed.add(commit)
            continue
        _, mode, _, oid, status = field.decode("ascii").split()
        path = next(fields).decode("utf-8")
        if status != "D":
            entries.append((commit, mode, oid, path))
    if listed != set(commits):
        raise ValueError("git diff-tree did not list every commit.")
    return entries


def _blob(objects: subprocess.Popen, oid: str) -> bytes:
    """One blob from a running `git cat-file --batch`: a process per blob made
    the audit take many minutes on Windows."""
    objects.stdin.write(oid.encode("ascii") + b"\n")
    objects.stdin.flush()
    header = objects.stdout.readline().split()      # b"<oid> blob <size>", or b"<oid> missing"
    if len(header) != 3 or header[:2] != [oid.encode("ascii"), b"blob"]:
        raise ValueError(f"Git could not read blob {oid}.")
    size = int(header[2])
    data = objects.stdout.read(size + 1)            # the content, then a newline
    if data[size:] != b"\n":
        raise ValueError(f"Git could not read blob {oid}.")
    return data[:size]


def _private(path: str) -> bool:
    lowered = path.casefold()
    name = PurePosixPath(lowered).name
    return (lowered.startswith(PRIVATE_ROOTS) or lowered in PRIVATE_FILES
            or name == ".env" or name.startswith(".env.") and name != ".env.example"
            or PurePosixPath(lowered).suffix in PRIVATE_SUFFIXES)


def audit(repo: Path) -> list[str]:
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true":
        raise ValueError("Fetch full history before auditing (shallow repository refused).")
    commits = _git(repo, "rev-list", "--all").decode("ascii").splitlines()
    if not commits:
        raise ValueError("No committed history to audit; commit locally before publishing.")
    findings, seen, blobs = [], set(), {}
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=repo,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as objects:
        for commit, mode, oid, path in _entries(repo, commits):
            key = (path, mode, oid)
            if key in seen:
                continue
            seen.add(key)
            reason = None
            if _private(path):
                reason = "private-by-policy path"
            elif mode not in ("100644", "100755"):
                reason = "symlink or submodule requires separate review"
            else:
                if oid not in blobs:
                    data = _blob(objects, oid)
                    try:
                        data.decode("utf-8")
                        blobs[oid] = b"\0" not in data
                    except UnicodeDecodeError:
                        blobs[oid] = False
                if not blobs[oid]:
                    reason = "binary content requires separate review"
            if reason:
                findings.append(f"{commit[:12]} {path!r}: {reason}")
    if objects.returncode:
        raise ValueError(f"git cat-file failed with exit code {objects.returncode}.")
    return findings


def main() -> int:
    try:
        findings = audit(Path.cwd())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Public audit could not complete: {exc}", file=sys.stderr)
        return 2
    if findings:
        print("\n".join(findings), file=sys.stderr)
        return 1
    print("Public path/content-type audit passed for all reachable commits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
