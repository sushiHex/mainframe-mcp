"""The two lanes.

knowledge: <repos_dir>/<repo>/{research,docs,machines,playbooks}/**/*.md + root
           context files (git-tracked; the rules are the ones the eval corpus
           was measured under — except research/sessions/, the retired v1
           server's raw capture lane, which may still exist on disk and stays
           separate from v2 captures).
capture:   <mainframe_dir>/captures/<repo>/*.md (immutable; quarantine/ and
           overflow/ subdirs are not indexed).
Lane membership is decided HERE, by which enumerator produced the file — never
by a path substring.
"""

import logging
import os
import re
from fnmatch import fnmatch, fnmatchcase
from pathlib import Path

from mainframe.core.classify import (CAPTURE_LANE, KNOWLEDGE_DIRS, KNOWLEDGE_LANE,
                                     _ROOT_LOWER)  # _ROOT_LOWER: one shared source of case-folded root names
from mainframe.core.hashing import content_hash
from mainframe.core.indexer import LaneFile
from mainframe.core.paths import canonical, folded
from mainframe.memory.frontmatter import split

logger = logging.getLogger(__name__)

# An agent's own working tree inside a project is that agent's STATE, not the
# project's knowledge. `.claude` was already skipped and `.hermes` was not, which
# is the shape of the defect rather than a missing entry: the set enumerated
# instances of a category instead of naming it, so the next tool to keep state in
# a dotted directory repeats the bug. Add to this set, not to SKIP_DIRS below.
#
# Not hypothetical, and not only duplicates: on the maintainer's corpus `.hermes`
# trees supplied 14,795 of 63,072 indexed rows (23.5%) and 1,670 of the 2,297
# repeated-content chunks (73%), because a runtime tree keeps candidate and
# parity-check COPIES of the project's own docs. Knowledge that matters belongs
# in `docs/` or `research/`, where it also survives a cache being cleared.
AGENT_DIRS = frozenset({".claude", ".hermes"})
SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "extracted", "raw",
                       ".lancedb", "index.lancedb", ".models", "eval", "build", "dist",
                       "tmp"}) | AGENT_DIRS
SKIP_FILES = frozenset({"README.md", "CONTRIBUTING.md", "CHANGELOG.md", "LICENSE.md",
                        "TODO.md", "NEWS.md", "SCORECARD.md"})
ADHOC_PROJECT = "_adhoc"
QUARANTINE = "quarantine"
OVERFLOW = "overflow"
SAFE_NAME_RE = re.compile(r"^(?:_adhoc|[A-Za-z0-9][A-Za-z0-9._-]*)$")

_SKIP_DIRS_L = frozenset(d.lower() for d in SKIP_DIRS)
_SKIP_FILES_L = frozenset(f.lower() for f in SKIP_FILES)
_KNOWLEDGE_DIRS_L = frozenset(d.lower() for d in KNOWLEDGE_DIRS)


def safe_name(name: str) -> str:
    """Reject anything that could escape a lane when joined into a path."""
    if not isinstance(name, str) or not SAFE_NAME_RE.match(name):
        raise ValueError(f"unsafe project/slug name: {name!r}")
    return name


def by_canonical_path(files: list) -> list:
    """One LaneFile per canonical path, first spelling wins.

    A link that reaches an in-root file under a second name (a junction from
    `docs/` into `research/`) walks the same document twice. The canonical path
    is a document's identity everywhere else in the system (`core/paths.py`),
    so the enumerators speak it too rather than handing the pipeline the same
    file twice in one batch."""
    out: dict = {}
    for lf in files:
        out.setdefault(lf.path, lf)      # first wins: the enumerators walk in sorted order
    return list(out.values())


def capture_id_of(path) -> str:
    """The stable identity of a capture: its frontmatter `capture_id`, else
    the first 16 hex of the normalized body hash (legacy files). Frontmatter
    always sits in the first few lines, so try a cheap 4 KB head read first —
    only a legacy (no capture_id) file needs to pay for reading the whole body."""
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as f:
        head = f.read(4096)
    head_fields, _ = split(head)
    head_cid = head_fields.get("capture_id", "").strip()
    if head_cid:
        return head_cid
    text = p.read_text(encoding="utf-8", errors="replace")
    fields, body = split(text)
    cid = fields.get("capture_id", "").strip()
    return cid or content_hash(body)[:16]


def _in_knowledge(low) -> bool:
    """The directory half of the knowledge rule. `low` = the case-folded
    directory parts below the project dir."""
    return (not any(p in _SKIP_DIRS_L for p in low)
            # The v1 raw capture lane is separate from v2 knowledge and captures.
            and not any(a == "research" and b == "sessions" for a, b in zip(low, low[1:]))
            and any(p in _KNOWLEDGE_DIRS_L for p in low))


def _is_link(d: Path, root_real: str) -> bool:
    """Is directory `d` a junction or symlink rather than a real child of
    `root_real`? Links are not enumerated: the real directory is, under its own
    name, or it is outside the root."""
    return os.path.normcase(os.path.realpath(d)) != os.path.normcase(os.path.join(root_real, d.name))


class Lanes:
    def __init__(self, config: dict):
        self.repos_dir = Path(config["paths"]["repos_dir"])
        self.mainframe_dir = Path(config["paths"]["mainframe_dir"])
        self.captures = self.mainframe_dir / "captures"
        self.include_projects = list(config["paths"].get("include_projects", []) or [])
        self.exclude_projects = list(config["paths"].get("exclude_projects", []) or [])
        self.skipped_projects = 0
        # realpath of a not-yet-existing dir is fine (no error, just no symlink to resolve);
        # cached once so resolve() and the walkers don't re-stat on every call.
        self._repos_real = os.path.realpath(self.repos_dir)
        self._mainframe_real = os.path.realpath(self.mainframe_dir)
        self._captures_real = os.path.realpath(self.captures)

    def in_scope(self, project_name: str) -> bool:
        included = not self.include_projects or any(
            fnmatchcase(project_name, g) for g in self.include_projects)
        return included and not self.excluded(project_name)

    def excluded(self, project_name: str, fs_case: bool = False) -> bool:
        """`fs_case` matches by the filesystem's case rules (case-blind on
        Windows), for a name the filesystem itself resolved."""
        match = fnmatch if fs_case else fnmatchcase
        return any(match(project_name, g) for g in self.exclude_projects)

    def project(self, name: str):
        """(its enumerated name, its directory) for the project under repos_dir
        that the filesystem opens as `name`, or None. Windows opens `secretrepo`
        as `SecretRepo`, so the name is matched against the enumeration by the
        filesystem's case rules, and the caller gets the enumerated identity to
        apply exclusions to. A junction or symlink is not followed, as the
        enumerators do not follow it. A repos_dir that cannot be listed
        raises OSError: "could not look" is never "absent"."""
        want = os.path.normcase(name)
        for d in sorted(self.repos_dir.iterdir()):
            if (os.path.normcase(d.name) == want and not d.name.startswith(".") and d.is_dir()
                    and not _is_link(d, self._repos_real)):
                return d.name, d
        return None

    # ---- membership ----

    def _covers(self, project: str) -> bool:
        """Does the knowledge lane read this project? A dotted directory is never one."""
        return not project.startswith(".") and self.in_scope(project)

    def _member(self, path: str):
        """THE lane rule: (lane, project) for a forward-slash path judged from
        its spelling alone, or None. `resolve()` asks it about a real file,
        `could_belong()` about a path that may no longer exist."""
        rel = self._rel_parts(path, self._captures_real)
        if rel is not None:
            if len(rel) == 2 and SAFE_NAME_RE.match(rel[0]) and rel[1].lower().endswith(".md"):
                return CAPTURE_LANE, rel[0]
            return None
        rel = self._rel_parts(path, self._repos_real)
        if rel is None or len(rel) < 2 or not self._covers(rel[0]) or not self._classify(rel[1:-1], rel[-1]):
            return None
        return KNOWLEDGE_LANE, rel[0]

    def resolve(self, path):
        """Lane membership for ONE path — same rule as the enumerators."""
        return self._resolved(os.path.realpath(path))

    def _resolved(self, real: str):
        """`resolve()` for a path `realpath` has already resolved: its on-disk
        spelling, no symlink left in it."""
        member = self._member(Path(real).as_posix()) if os.path.isfile(real) else None
        return LaneFile(folded(real), *member) if member else None

    # ---- knowledge ----

    @staticmethod
    def _classify(parts, name: str) -> bool:
        """THE knowledge rule, shared by knowledge_files() and `_member`:
        `parts` = directory parts below the project dir, `name` = file name.
        Case-insensitive throughout so a mixed-case dir/file spelling on disk
        still matches (Windows especially)."""
        n = name.lower()
        if not n.endswith(".md") or n in _SKIP_FILES_L:
            return False
        low = [p.lower() for p in parts]
        return _in_knowledge(low) if low else n in _ROOT_LOWER

    def _contained(self, path, root: str, lane: str, project: str):
        """The LaneFile for `path`, or None when the CANONICAL path is not a
        member of this lane under `root`.

        A walked path can lie about itself in two ways, and both are settled on
        the canonical spelling — the identity the index stores.

        It can LEAVE the root: what gets indexed is a link's TARGET, so
        `docs/leak.md -> C:/secrets/x.md` pulls foreign, possibly secret
        content into the index. Testing against the root the file was
        ENUMERATED from also keeps attribution honest — a link into another
        repo is that repo's file, and its own enumeration finds it under its
        own name.

        It can stay inside and still NOT BE A MEMBER: with
        `proj/docs/vendor -> proj/src`, the walk classified `docs/vendor/x.md`
        as knowledge while the stored path was `proj/src/x.md`, which
        `resolve()` rejects. `rescan` then found the same document in both
        `todo` and `vanished` and upserted and deleted it forever, calling
        `optimize()` each round — the version churn the optimize cooldown
        exists to prevent. So membership is re-asked of `resolve()`, the one
        authoritative rule, on the canonical path.

        Lane and project stay with the ENUMERATION: it knows the on-disk
        spelling of the project name, which the case-folded canonical path no
        longer carries."""
        real = os.path.realpath(path)       # once per file: it is most of a rescan's cost
        c = folded(real)
        if self._rel_parts(c, root) is None:
            logger.warning("skipping %s: resolves to %s, outside %s", path, c, root)
            return None
        member = self._resolved(real)
        if member is None or member.lane != lane:
            logger.warning("skipping %s: %s is not a member of the %s lane", path, c, lane)
            return None
        return LaneFile(c, lane, project)

    def knowledge_files(self) -> list:
        self.skipped_projects = 0
        out = []
        if not self.repos_dir.exists():
            return out
        for project_dir in sorted(self.repos_dir.iterdir()):
            if not project_dir.is_dir() or project_dir.name.startswith(".") or _is_link(project_dir, self._repos_real):
                continue
            project = project_dir.name
            if not self.in_scope(project):
                self.skipped_projects += 1
                continue
            project_root = canonical(project_dir)
            for dirpath, dirnames, filenames in os.walk(project_dir):
                rel = Path(dirpath).relative_to(project_dir).parts
                parent = rel[-1].lower() if rel else None
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d.lower() not in _SKIP_DIRS_L
                    and not (parent == "research" and d.lower() == "sessions"))
                for fn in sorted(filenames):
                    if not self._classify(rel, fn):
                        continue
                    lf = self._contained(Path(dirpath) / fn, project_root, KNOWLEDGE_LANE, project)
                    if lf is not None:
                        out.append(lf)
        return by_canonical_path(out)

    def ensure_dirs(self):
        self.captures.mkdir(parents=True, exist_ok=True)

    def watch_roots(self) -> list:
        """The directories the watcher observes recursively. With an
        `include_projects` allowlist this is the in-scope project dirs, NOT all
        of `repos_dir`: excluded repositories' build/git churn
        would otherwise land on the single watchdog dispatcher thread and can
        overflow ReadDirectoryChangesW. Re-evaluated on every watcher start, so
        a project (or `repos_dir` itself) created later is picked up."""
        roots = []
        if self.include_projects:
            try:
                roots = [d for d in sorted(self.repos_dir.iterdir()) if d.is_dir() and self._covers(d.name)]
            except OSError:
                pass
        elif self.repos_dir.exists():
            roots = [self.repos_dir]
        if self.captures.exists():
            roots.append(self.captures)
        return roots

    # ---- watcher predicates (pure string; no realpath, no stat) ----

    @staticmethod
    def _rel_parts(path_fwd: str, root):
        """`path_fwd`'s parts below `root`, () for the root itself, None when it
        is not under it. Case-folded like `canonical`, string-only: the watcher
        calls this for EVERY filesystem event, and the event may describe a
        path that no longer exists."""
        root_fwd = str(root).replace("\\", "/").rstrip("/")
        a, b = os.path.normcase(path_fwd), os.path.normcase(root_fwd)
        if a == b:
            return ()
        if not a.startswith(b + os.path.normcase("/")):
            return None
        return tuple(p for p in path_fwd[len(root_fwd) + 1:].split("/") if p)

    def could_belong(self, path) -> bool:
        """Could this PATH be a lane member, judged from its spelling alone?

        The watcher's file-relevance predicate. `resolve()` cannot serve here:
        it starts with `realpath` + `is_file`, so a delete event (and the source
        half of a rename) is always rejected — the file is already gone — and
        removals silently depended on a full-lane rescan. It is also a
        syscall pair per event before any cheap rejection.

        Deliberately an OVER-approximation (it cannot see symlinks or whether
        the path is a file): everything it admits is resolved authoritatively
        by the pipeline, which no-ops a non-member and turns a vanished ledger
        path into a delete."""
        return self._member(str(path).replace("\\", "/")) is not None

    def dir_matters(self, path) -> bool:
        """Should a DIRECTORY event on this path trigger a reconciling rescan?

        True for `repos_dir`, the captures root and a `captures/<project>` dir
        (a new project may have appeared), for a project directory itself, and
        for a KNOWLEDGE-dir subtree inside an in-scope project.

        The knowledge-dir requirement is the point: watchdog emits a
        DirModified on the PARENT of every changed file, so without it a build
        under `src/`, a test-fixture write or a `.pytest_cache` refresh in any
        in-scope repo costs a full-lane rescan. Nothing outside a knowledge dir
        (or a project root, where the root context files live) can change what
        an enumeration would find. Nested layouts still work: `packages/x/docs`
        has `docs` among its parts.

        ALWAYS False for `mainframe_dir` and everything under it except the
        capture lane — otherwise, with `mainframe_dir` nested under
        `repos_dir`, the index's own `.lancedb`/`events.db`/`daemon.log` writes
        would flag a rescan after every batch, forever."""
        p = str(path).replace("\\", "/")
        if self._rel_parts(p, self._mainframe_real) is not None:
            rel = self._rel_parts(p, self._captures_real)
            # The capture lane is flat: quarantine/ and overflow/ (and anything
            # deeper) are not indexed.
            return rel is not None and len(rel) <= 1
        rel = self._rel_parts(p, self._repos_real)
        if rel is None:
            return False
        if not rel:
            return True
        if not self._covers(rel[0]):
            return False
        low = [d.lower() for d in rel[1:]]
        return not low or _in_knowledge(low)      # the project dir itself, or a knowledge subtree

    # ---- capture ----

    def capture_dir(self, project: str) -> Path:
        return self.captures / safe_name(project)

    def quarantine_dir(self, project: str) -> Path:
        return self.capture_dir(project) / QUARANTINE

    def overflow_dir(self, project: str) -> Path:
        return self.capture_dir(project) / OVERFLOW

    def capture_files(self, project: str | None = None) -> list:
        if project is not None:
            safe_name(project)
        if not self.captures.exists():
            return []
        projects = [project] if project else sorted(
            p.name for p in self.captures.iterdir() if p.is_dir() and SAFE_NAME_RE.match(p.name))
        out = []
        for proj in projects:
            d = self.captures / proj
            if not d.is_dir() or _is_link(d, self._captures_real):
                continue
            project_root = canonical(d)
            # top level only, case-insensitive .md (POSIX glob is case-sensitive): quarantine/overflow excluded
            for f in sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".md"):
                lf = self._contained(f, project_root, CAPTURE_LANE, proj)
                if lf is not None:
                    out.append(lf)
        return by_canonical_path(out)

    def all_files(self) -> list:
        return self.knowledge_files() + self.capture_files()
