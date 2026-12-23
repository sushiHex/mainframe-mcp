"""Canonical path identity.

Every path that is stored, compared, hashed, or placed in a SQL predicate
goes through `canonical` first. `doc_id` is 128 bits of the canonical path
so it is safe inside filter strings; `doc_path` never is.
"""

import hashlib
import os
from pathlib import Path


def canonical(path) -> str:
    """Absolute, symlink-resolved, case-folded (Windows), forward-slash path."""
    return folded(os.path.realpath(str(path)))


def folded(real: str) -> str:
    """The canonical spelling of a path `realpath` has already resolved."""
    return os.path.normcase(real).replace("\\", "/")


def dir_prefix(path) -> str:
    """What every canonical path under the directory `path` starts with."""
    return canonical(path).rstrip("/") + "/"


def in_git_checkout(path) -> bool:
    """Is `path` in a Git working tree? A linked worktree's `.git` is a file."""
    resolved = Path(path).resolve()
    return any((p / ".git").exists() for p in (resolved, *resolved.parents))


def doc_id(canonical_path: str) -> str:
    """32-hex (128-bit) identity of a canonical path."""
    return hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()[:32]


def chunk_key(doc_id_: str, chunk_index: int) -> str:
    """Deterministic merge key: one row per (document, chunk position)."""
    return f"{doc_id_}#{chunk_index}"
