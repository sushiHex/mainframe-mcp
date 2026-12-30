"""The index loop's work unit: paths → canonical de-dup →
resolve lanes → prepare rows → ONE merge per batch of ≤ batch_cap prepared
files and ≤ batch_cap preidentified deletions → optimize if due → events. A
prepare-time vanished file can add one deletion per file, so a merged batch is
bounded by 2 × batch_cap deletions. Thread-agnostic: the MutationQueue provides
exclusion."""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

from mainframe.core.chunker import CHUNKER_REVISION
from mainframe.core.classify import declared_kind_of
from mainframe.core.indexer import UNCHANGED, VANISHED, DocFailure, chunk_document, prepare_document
from mainframe.core.paths import canonical, dir_prefix, doc_id, folded
from mainframe.core.store import optimize_due

logger = logging.getLogger(__name__)


@dataclass
class IndexRunResult:
    """One index()/rescan()/rebuild() call's outcome.

    `empty` = files that currently chunk to nothing (including emptied ones).
    `emptied` (subset of `empty`) = those that previously had rows in the
    store — a genuine change, since their stale rows are deleted. A file that
    has ALWAYS been empty is counted in `empty` but is never written to the
    store, so it never bumps `emptied` or `changed` (a never-indexed
    empty file must not write a delete on every scan)."""

    files: int = 0
    upserted_rows: int = 0
    deleted_docs: int = 0
    emptied: int = 0
    unchanged: int = 0
    empty: int = 0
    failed: list = field(default_factory=list)
    batches: int = 0
    seconds: float = 0.0
    prune_skipped: bool = False    # this run deleted nothing, deliberately (see _run)

    @property
    def changed(self) -> bool:
        return self.upserted_rows > 0 or self.deleted_docs > 0 or self.emptied > 0

    def as_dict(self) -> dict:
        return {"files": self.files, "upserted_rows": self.upserted_rows, "deleted_docs": self.deleted_docs,
                "emptied": self.emptied, "unchanged": self.unchanged, "empty": self.empty,
                "failed": self.failed[:10], "failed_count": len(self.failed), "batches": self.batches,
                "seconds": round(self.seconds, 1), "prune_skipped": self.prune_skipped}


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _directories(path: str):
    """Every directory above a canonical path."""
    while (cut := path.rfind("/")) > 0:
        path = path[:cut]
        yield path


class IndexPipeline:
    def __init__(self, lanes, store, models, config: dict, events):
        self.lanes, self.store, self.models, self.config, self.events = lanes, store, models, config, events
        self.chunk_cfg = config["chunker"]
        self.batch_cap = int(config["index"].get("batch_cap", 200))
        if self.batch_cap < 1:
            raise ValueError("index.batch_cap must be >= 1")
        self.empty_paths: set = set()
        self.last_run = None
        self.doc_count = None      # set by _run(); status() uses it to avoid a ledger scan per call
        self._contextualizer = None
        self._ledger: dict | None = None   # {doc_path: file_hash}; see _ledger_view()
        self.ledger_degraded = False       # True while the scan is failing: nothing may be pruned
        self._holding: set = set()         # every directory above a document; see holds_documents()
        self._last_optimize = float("-inf")

    def _ctx(self):
        if not self.config.get("contextual", {}).get("enabled"):
            return None
        if self._contextualizer is None:
            from mainframe.core.contextual import Contextualizer
            self._contextualizer = Contextualizer(self.config)
        return self._contextualizer

    def _ledger_view(self) -> dict:
        """THE ledger: derived from a projected scan the first time
        it is needed, then maintained in memory by `_run_batch` — every write
        goes through the single mutation thread, so this dict is authoritative
        between batches. It is rebuilt from the scan when the process restarts
        and reset to {} by `rebuild()`. There is no manifest file.

        A FAILED scan is not an empty index. The failure is never cached,
        so the next run retries it; until one succeeds `ledger_degraded` stands
        and `_run` prunes nothing. Caching `{}` here — which is what swallowing
        the exception amounted to — made every ghost row unprunable for the
        life of the process."""
        if self._ledger is None:
            try:
                self._ledger = self.store.ledger()
            except Exception as e:
                logger.warning(f"ledger unavailable ({e}); this run will index but prune nothing")
                self.ledger_degraded = True
                return {}
            self.ledger_degraded = False
            self._holding.update(d for p in self._ledger for d in _directories(p))
        return self._ledger

    # ---- public ----

    def holds_documents(self, path) -> bool:
        """Does the index hold documents below this directory, or is it about
        to? The watcher asks about one that is already gone, from its own
        thread, so this reads the spelling and a set that only grows: a
        directory that has emptied since costs one job that finds nothing."""
        return folded(str(path)) in self._holding

    def index(self, paths) -> IndexRunResult:
        ledger = self._ledger_view()
        todo, gone = [], []
        for c in dict.fromkeys(canonical(p) for p in paths):      # canonical FIRST, then de-dup
            lf = self.lanes.resolve(c)
            if lf is not None:
                todo.append(lf)
            else:
                gone.append(c)
        self.empty_paths.difference_update(gone)
        deleted = [c for c in gone if c in ledger]
        # A directory moved or recycled as a whole is ONE event, so its path
        # stands for everything the ledger holds below it. Whatever is still
        # there, `_run_batch` keeps.
        below = tuple(c + "/" for c in gone if c in self._holding)
        if below:
            deleted += [p for p in ledger if p.startswith(below)]
        return self._run(todo, deleted, "index")

    def rescan(self, project: str | None = None) -> IndexRunResult:
        """Reconcile the lanes with the ledger. A known doc is `vanished` when
        it no longer RESOLVES — gone from disk, or still there but no longer a
        lane member because the scope changed. Without the second half,
        narrowing `include_projects` left the dropped project's rows searchable
        forever and only a full `rebuild` could reconcile them."""
        lanefiles = [lf for lf in self.lanes.all_files() if project is None or lf.project == project]
        known = self._ledger_view()
        prune_skipped = not self.lanes.repos_dir.exists()
        if prune_skipped:
            # Per root: captures live under mainframe_dir, so an absent repos_dir
            # says nothing about them and a retracted one still leaves the index.
            logger.warning(f"rescan: repos_dir {self.lanes.repos_dir} is unavailable; skipping prune "
                           "of its knowledge so an absent root cannot wipe the index")
            prunable = (self._capture_prefix(project),)
        elif project is not None:
            # The project's captures too: a retracted one (moved into quarantine/) no longer resolves.
            prunable = (dir_prefix(self.lanes.repos_dir / project), self._capture_prefix(project))
        else:
            prunable = ("",)
        # What the walk just found resolves; one deleted since is VANISHED in _run_batch.
        found = {lf.path for lf in lanefiles}
        vanished = [p for p in known
                    if p.startswith(prunable) and p not in found and self.lanes.resolve(p) is None]
        # Only a full rescan compares: it is the one run that sees every lane file.
        # An unavailable root is not compared at all: its rows are kept but never examined.
        t_compare = time.monotonic()
        rechunk, complete = (self._rechunk_set(lanefiles, known)
                             if project is None and not prune_skipped
                             and self.store.chunker_revision() < CHUNKER_REVISION
                             else (frozenset(), False))
        t_compare = time.monotonic() - t_compare
        rep = self._run(lanefiles, vanished, "rescan", prune_skipped=prune_skipped,
                        force=self._reclassify(project) | rechunk)
        rep.seconds += t_compare
        self.last_run["seconds"] = round(rep.seconds, 1)
        # Recorded only when EVERY doc was examined and every mismatch re-indexed.
        if complete and not any(f["file"] in rechunk for f in rep.failed):
            self.store.record_chunker_revision(CHUNKER_REVISION)
        self.events.emit("index.rescan", project=project, **rep.as_dict())
        return rep

    def _capture_prefix(self, project: str | None = None) -> str:
        """The path prefix of the capture lane, or of one project's captures."""
        return dir_prefix(self.lanes.captures if project is None else self.lanes.capture_dir(project))

    def _reclassify(self, project: str | None) -> frozenset:
        """Capture docs whose rows say `session` but whose file now declares a
        published kind (indexed before the kind was published). A failed scan
        forces nothing: the next rescan retries, and pruning is unaffected."""
        try:
            paths = self.store.session_capture_paths()
        except Exception as e:
            logger.warning(f"rescan: reclassification scan failed ({e}); nothing forced")
            return frozenset()
        prefix = "" if project is None else self._capture_prefix(project)
        return frozenset(p for p in paths if p.startswith(prefix) and declared_kind_of(p) != "session")

    def _rechunk_set(self, lanefiles: list, known: dict) -> tuple[frozenset, bool]:
        """(docs to force, complete): indexed docs whose stored chunk layout
        differs from what the chunker produces today, i.e. rows written by an
        older `CHUNKER_REVISION`, which the content hash cannot flag because the
        file did not change. Captures included — they share the chunker.
        `complete` is False when any doc went unexamined: the stored rows could
        not be read (nothing is forced), the ledger is degraded (an empty `known`
        would read as "nothing to repair"), or a doc could not be read or
        chunked. The caller then leaves the revision unrecorded so the next full
        rescan retries; pruning is unaffected."""
        if self.ledger_degraded:
            return frozenset(), False
        try:
            stored = self.store.chunk_layouts()
        except Exception as e:
            logger.warning(f"rescan: chunk comparison scan failed ({e}); nothing forced")
            return frozenset(), False
        mismatched, complete = set(), True
        for lf in lanefiles:
            if lf.path not in known:
                continue
            try:
                text = Path(lf.path).read_text(encoding="utf-8")
                chunks, _ = chunk_document(lf, text, self.chunk_cfg)
            except FileNotFoundError:
                continue            # gone since discovery: the run deletes its rows
            except Exception as e:
                logger.warning(f"rescan: could not compare {lf.path} ({e}); revision stays unrecorded")
                complete = False
                continue
            if [(c.chunk_index, c.heading, c.char_start, c.char_end) for c in chunks] != stored.get(lf.path, []):
                mismatched.add(lf.path)
        return frozenset(mismatched), complete

    def rebuild(self) -> IndexRunResult:
        self.store.drop()
        self._ledger = {}                  # the table is gone: the cache is authoritative again
        self.ledger_degraded = False
        self.empty_paths.clear()
        self._last_optimize = float("-inf")     # the indexes went with the table
        rep = self.rescan()
        self.last_run["kind"] = "rebuild"
        self.events.emit("index.rebuild", **rep.as_dict())
        return rep

    def optimize_if_due(self) -> bool:
        """Optimize if the index needs it (`store.optimize_due`) and the last
        attempt is a cooldown old. Asked after every change and by the daemon's
        clock: the ONE place that paces it, because an attempt that fails, or
        does not clear its reason, leaves the reason standing."""
        cooldown = float(self.config["index"].get("optimize_cooldown_seconds", 900))
        if (time.monotonic() - self._last_optimize < cooldown
                or not optimize_due(self.store.index_health(), self.config)):
            return True
        return self.optimize()

    def optimize(self) -> bool:
        """Repair the indexes, compact, and report it. Emits index.missing when
        the chunk_key index still isn't there."""
        self._last_optimize = time.monotonic()
        ok = self.store.optimize()
        health = self.store.index_health()
        self.events.emit("optimize.done" if ok else "optimize.failed", **health)
        if health["rows"] > 0 and not any(list(i["columns"]) == ["chunk_key"] for i in health["indexes"]):
            self.events.emit("index.missing", column="chunk_key")
        return ok

    # ---- internals ----

    def _run(self, todo: list, deleted: list, kind: str, prune_skipped: bool = False,
             force: frozenset = frozenset()) -> IndexRunResult:
        """The shared batching loop for index()/rescan(): merge each incoming
        ≤batch_cap prepared-file group with its ≤batch_cap preidentified
        deletions. Prepare-time vanished files can add at most one deletion per
        prepared path, so one merge can contain up to 2 × batch_cap deletions.
        Optimize once at the end if the changes made one due
        (`optimize_if_due`). A mid-run upsert_batch exception
        leaves earlier batches already committed; the in-memory ledger was
        updated only for the batches that
        actually landed, so the next call picks up where it left off — the
        caller (Mainframe.submit) is responsible for requeuing any paths that
        never got attempted."""
        # BEFORE anything is embedded. The store refuses a stale write at the
        # merge, which is the invariant; asking here as well is what keeps a
        # drifted index from costing a full GPU pass over the batch every
        # debounce window for a write that cannot land until a rebuild.
        self.store.refuse_if_stale("indexing")
        t0 = time.monotonic()
        started_at = datetime.now()
        rep = IndexRunResult()
        ledger = self._ledger_view()
        rep.prune_skipped = prune_skipped or self.ledger_degraded
        todo = sorted(todo, key=lambda f: f.path)
        deleted = sorted(set(deleted))
        rep.files = len(todo)
        # Before anything is read: a directory can leave while its documents are
        # embedded, and its one event must not find it unknown.
        self._holding.update(d for lf in todo for d in _directories(lf.path))
        for chunk, dels in zip_longest(_chunks(todo, self.batch_cap), _chunks(deleted, self.batch_cap), fillvalue=[]):
            self._run_batch(chunk, dels, ledger, rep, force)
            rep.batches += 1
        if rep.changed:
            self.optimize_if_due()
        rep.seconds = time.monotonic() - t0
        self.last_run = {"kind": kind, "at": started_at.isoformat(timespec="seconds"), **rep.as_dict()}
        if not self.ledger_degraded:
            self.doc_count = len(ledger)  # the in-memory ledger is authoritative after a run
        return rep

    def _prunable(self, paths: list) -> list:
        """Which of these absent documents may be deleted: asked once, before
        every write, whoever noticed the absence.

        None against a ledger that could not be read ("absent" is then
        indistinguishable from "unreadable"). Only captures while `repos_dir`
        itself is absent: an unmounted drive must not wipe the index, and
        captures do not live there (#79)."""
        if self.ledger_degraded:
            return []
        if self.lanes.repos_dir.exists():
            return paths
        captures = self._capture_prefix()
        return [p for p in paths if p.startswith(captures)]

    def _run_batch(self, chunk, deleted_paths, ledger, rep: IndexRunResult, force: frozenset = frozenset()):
        failed_before = len(rep.failed)
        docs = []
        deleted_paths = list(deleted_paths)
        ctx = self._ctx()

        def embed(texts):
            # The ONLY thing that runs under the model lock. Everything
            # `prepare_document` does before calling it — file read, hash,
            # secret scrub, frontmatter split, chunking, and (when enabled) the
            # contextualizer's API round-trip — runs outside `Models.invoke`, so
            # a search's query embedding and rerank never queue behind a batch's
            # disk/CPU/network work, and an unchanged file never takes the lock
            # or forces a model load at all.
            return self.models.invoke("embedder", lambda model: model.embed(texts))

        for lf in chunk:
            out = prepare_document(lf, self.chunk_cfg, embed, known_hash=None if lf.path in force else ledger.get(lf.path),
                                   contextualizer=ctx)
            if out is VANISHED:
                self.empty_paths.discard(lf.path)
                if lf.path in ledger:
                    deleted_paths.append(lf.path)
            elif out is UNCHANGED:
                rep.unchanged += 1
            elif isinstance(out, DocFailure):
                rep.failed.append({"file": out.doc_path, "error": out.error})
            elif out.rows:
                self.empty_paths.discard(lf.path)
                docs.append(out)
            else:
                # Chunks to nothing. Only a genuine emptying (the store still
                # holds old rows for this doc) is worth a write — a file that
                # was NEVER indexed must not issue a delete every scan.
                rep.empty += 1
                self.empty_paths.add(lf.path)
                if lf.path in ledger:
                    rep.emptied += 1
                    docs.append(out)
        # Looked at again now: the absence was noticed earlier, and a drive that
        # dropped out may be back. The root is asked about AFTER its files, so an
        # outage that starts in between is seen too.
        gone = sorted(p for p in set(deleted_paths) if self.lanes.resolve(p) is None)
        deleted_paths = self._prunable(gone)
        rep.prune_skipped |= len(deleted_paths) < len(gone)
        deleted_ids = [doc_id(p) for p in deleted_paths]
        upserted = 0
        if docs or deleted_ids:
            try:
                res = self.store.upsert_batch(docs, deleted_ids)
            except Exception:
                self._ledger = None     # part of it may have landed: ask the table
                raise
            upserted = res.upserted_rows
            rep.upserted_rows += upserted
            rep.deleted_docs += res.deleted_docs
            for d in docs:
                if d.rows:
                    ledger[d.doc_path] = d.rows[0]["file_hash"]
                else:
                    ledger.pop(d.doc_path, None)
            for p in deleted_paths:
                ledger.pop(p, None)
        failed = [f["file"] for f in rep.failed[failed_before:]]
        if docs or deleted_ids or failed:       # a rescan is mostly batches in which nothing happened
            self.events.emit("index.batch", files=len(chunk), upserted_rows=upserted,
                             deleted_docs=len(deleted_ids), failed=failed)
