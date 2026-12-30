import json
import shutil
import time
import types
from pathlib import Path

import pytest

from mainframe.core.paths import canonical
from mainframe.core.pipeline import IndexPipeline
from mainframe.memory.lanes import Lanes
from mainframe.service.events import EventStore
from v2.conftest import FakeEmbedder
from v2.fakes import fake_models
from v2.helpers import link_dir, write_md


def _pipe(cfg, store, tmp_path):
    return IndexPipeline(Lanes(cfg), store, fake_models(cfg), cfg, EventStore(tmp_path / "ev.db"))


def _raises_scan(*_a, **_kw):
    raise RuntimeError("scan boom")


def test_index_new_modified_deleted_unchanged_emptied(cfg, store, tmp_path):
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha text here.\n")
    b = write_md(r / "docs" / "b.md", "# b\n\nbeta text here.\n")
    pipe = _pipe(cfg, store, tmp_path)
    rep = pipe.index([str(a), str(b), str(a)])               # duplicate raw path
    assert rep.files == 2 and rep.upserted_rows == 2 and rep.changed and rep.batches == 1
    assert store.ledger().keys() == {canonical(a), canonical(b)}
    assert pipe.index([str(a)]).unchanged == 1
    a.write_text("# a\n\nalpha text CHANGED.\n", encoding="utf-8")
    b.unlink()
    rep = pipe.index([str(a), str(b)])
    assert rep.upserted_rows == 1 and rep.deleted_docs == 1 and store.ledger().keys() == {canonical(a)}
    a.write_text("   \n", encoding="utf-8")                   # emptied: rows go, and that IS a change
    rep = pipe.index([str(a)])
    assert rep.emptied == 1 and rep.empty == 1 and rep.changed and store.ledger() == {}
    assert pipe.empty_paths == {canonical(a)}
    assert pipe.last_run["emptied"] == 1


def test_index_ignores_unresolvable_and_reports_failures(cfg, store, tmp_path):
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    outside = write_md(r / "src" / "notes.md", "# not knowledge")
    empty = write_md(r / "docs" / "e.md", "  \n")
    pipe = _pipe(cfg, store, tmp_path)
    rep = pipe.index([str(outside), str(empty), str(r / "docs" / "missing.md")])
    assert rep.files == 1 and rep.empty == 1 and rep.upserted_rows == 0 and not rep.changed
    assert store.count_rows() == 0 and pipe.empty_paths == {canonical(empty)}
    # a never-indexed empty file must never write to the store — not even
    # a no-op delete — so repeated scans cannot grow LanceDB version history.
    v = store.index_health()["versions"]
    pipe.index([str(empty)])
    pipe.index([str(empty)])
    assert store.index_health()["versions"] == v
    assert store.count_rows() == 0


def test_a_directory_that_is_gone_takes_its_documents_with_it(cfg, store, tmp_path):
    """One event names the directory and none names its files, so the path
    stands for everything the ledger holds below it, and for nothing beside it."""
    docs = Path(cfg["paths"]["repos_dir"]) / "p" / "docs"
    for name in ("old/a.md", "old/deep/b.md", "older/c.md", "d.md"):
        write_md(docs / name, f"# {name}\n\ntext of {name}.\n")
    pipe = _pipe(cfg, store, tmp_path)
    assert pipe.rescan().upserted_rows == 4
    shutil.move(str(docs / "old"), str(tmp_path / "elsewhere"))
    assert pipe.index([str(docs / "old")]).deleted_docs == 2
    assert sorted(Path(p).name for p in store.ledger()) == ["c.md", "d.md"]


def test_events_from_a_root_that_is_gone_delete_nothing_but_captures(cfg, store, tmp_path):
    """An unmounted drive or a renamed root reports its files as deleted. The
    rescan already refused to believe it; the event path did not."""
    pipe, cap, doc = _retractable(cfg, store, tmp_path)
    cap.unlink()
    shutil.rmtree(cfg["paths"]["repos_dir"])
    for gone in (str(doc), cfg["paths"]["repos_dir"]):          # its files, or the root itself
        rep = pipe.index([gone])
        assert rep.prune_skipped is True and rep.deleted_docs == 0
    assert pipe.index([str(cap)]).deleted_docs == 1
    assert set(store.ledger()) == {canonical(doc)}


def test_a_document_that_is_back_is_not_deleted(cfg, store, tmp_path, monkeypatch):
    """A drive that drops out and returns between noticing the absence and
    writing: the root is there again when asked, and so is the document."""
    docs = Path(cfg["paths"]["repos_dir"]) / "p" / "docs"
    doc = write_md(docs / "a.md", "# a\n\nalpha.\n")
    pipe = _pipe(cfg, store, tmp_path)
    pipe.rescan()
    away = tmp_path / "away"
    run = pipe._run

    def returns_first(*a, **kw):
        shutil.move(str(away), str(docs))
        return run(*a, **kw)

    monkeypatch.setattr(pipe, "_run", returns_first)
    for path in (doc, docs):                    # the file's event, or its directory's
        shutil.move(str(docs), str(away))
        assert pipe.index([str(path)]).deleted_docs == 0
    assert set(store.ledger()) == {canonical(doc)}


@pytest.mark.parametrize("replace", [Path.mkdir, Path.touch], ids=["directory", "file"])
def test_what_takes_the_place_of_a_full_directory_keeps_nothing(cfg, store, tmp_path, replace):
    docs = Path(cfg["paths"]["repos_dir"]) / "p" / "docs"
    write_md(docs / "old" / "a.md", "# a\n\nalpha.\n")
    pipe = _pipe(cfg, store, tmp_path)
    pipe.rescan()
    shutil.move(str(docs / "old"), str(tmp_path / "elsewhere"))
    replace(docs / "old")
    assert pipe.index([str(docs / "old")]).deleted_docs == 1 and store.ledger() == {}


def test_a_directory_that_leaves_while_its_first_document_is_embedded(cfg, store, tmp_path, monkeypatch):
    """Its one event arrives before the rows do. Dropped as "holds nothing", it
    would leave rows for a document that is gone."""
    packages = Path(cfg["paths"]["repos_dir"]) / "p" / "packages"
    doc = write_md(packages / "x" / "docs" / "a.md", "# a\n\nalpha.\n")
    pipe = _pipe(cfg, store, tmp_path)
    invoke, known = pipe.models.invoke, []

    def leaves_meanwhile(role, fn):
        shutil.move(str(packages), str(tmp_path / "elsewhere"))
        known.append(pipe.holds_documents(str(packages)))       # what the watcher asks now
        return invoke(role, fn)

    monkeypatch.setattr(pipe.models, "invoke", leaves_meanwhile)
    assert pipe.index([str(doc)]).upserted_rows == 1 and known == [True]
    assert pipe.index([str(packages)]).deleted_docs == 1 and store.ledger() == {}


def test_after_a_write_that_failed_halfway_the_ledger_is_read_again(cfg, store, tmp_path, monkeypatch):
    """The rows are merged and THEN the deletions run. When those fail, the
    ledger in memory does not know the rows that did land."""
    docs = Path(cfg["paths"]["repos_dir"]) / "p" / "docs"
    old = write_md(docs / "old.md", "# old\n\nalpha.\n")
    pipe = _pipe(cfg, store, tmp_path)
    pipe.rescan()
    old.unlink()
    new = write_md(docs / "new.md", "# new\n\nbeta.\n")
    upsert = store.upsert_batch

    def fails_halfway(rows, deleted):
        upsert(rows, [])
        raise RuntimeError("the delete failed")

    monkeypatch.setattr(store, "upsert_batch", fails_halfway)
    with pytest.raises(RuntimeError):
        pipe.index([str(old), str(new)])
    monkeypatch.setattr(store, "upsert_batch", upsert)
    new.unlink()
    assert pipe.index([str(old), str(new)]).deleted_docs == 2 and store.ledger() == {}


def test_the_pipeline_knows_the_directories_above_its_documents(cfg, store, tmp_path):
    """From the spelling alone: the directory in question is already gone."""
    project = Path(cfg["paths"]["repos_dir"]) / "p"
    first = write_md(project / "packages" / "x" / "docs" / "a.md", "# a\n\nalpha.\n")
    pipe = _pipe(cfg, store, tmp_path)
    assert not pipe.holds_documents(str(project))
    pipe.index([str(first)])
    assert pipe.holds_documents(str(project / "packages")) and pipe.holds_documents(str(first.parent))
    assert not pipe.holds_documents(str(project / "src")) and not pipe.holds_documents(str(first))
    again = _pipe(cfg, store, tmp_path)         # a restart reads them from the ledger
    again.index([])
    assert again.holds_documents(str(project / "packages"))


def test_a_reason_that_optimize_does_not_clear_is_not_retried_by_every_change(cfg, store, tmp_path, monkeypatch):
    """The change and the clock share one cooldown, and a failed attempt counts."""
    docs = Path(cfg["paths"]["repos_dir"]) / "p" / "docs"
    pipe = _pipe(cfg, store, tmp_path)
    attempts = []
    monkeypatch.setattr(store, "optimize", lambda: attempts.append(1) or False)
    for i in range(4):
        pipe.index([str(write_md(docs / f"{i}.md", f"# {i}\n\ntext {i}.\n"))])
        pipe.optimize_if_due()
    assert len(attempts) == 1 and pipe.events.count("optimize.failed") == 1
    cfg["index"]["optimize_cooldown_seconds"] = 0
    pipe.optimize_if_due()
    assert len(attempts) == 2
    cfg["index"]["optimize_cooldown_seconds"] = 900
    pipe.optimize()                             # asked for by hand: never paced
    assert len(attempts) == 3


def test_a_rebuild_builds_its_indexes_whatever_the_cooldown_says(cfg, store, tmp_path):
    write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "a.md", "# a\n\nalpha.\n")
    pipe = _pipe(cfg, store, tmp_path)
    pipe.rescan()
    pipe.rebuild()
    assert {tuple(i["columns"]) for i in store.index_health()["indexes"]} == {("text",), ("chunk_key",)}


def test_a_small_change_does_not_rewrite_the_table(cfg, store, tmp_path):
    """An optimize costs the size of the table, not of the change. The first
    run builds the indexes; after it, one is due once per `optimize_fragments`
    changes, and what is not in the keyword index yet is still found."""
    cfg["index"].update(optimize_fragments=4, optimize_cooldown_seconds=0)
    docs = Path(cfg["paths"]["repos_dir"]) / "p" / "docs"
    write_md(docs / "first.md", "# first\n\nalpha text.\n")
    pipe = _pipe(cfg, store, tmp_path)
    pipe.rescan()
    assert pipe.events.count("optimize.done") == 1
    assert {tuple(i["columns"]) for i in store.index_health()["indexes"]} == {("text",), ("chunk_key",)}
    for i in range(3):
        pipe.index([str(write_md(docs / f"{i}.md", f"# {i}\n\nzanzibar{i} text.\n"))])
    assert pipe.events.count("optimize.done") == 1
    hits = store.table.search("zanzibar2", query_type="fts").to_list()
    assert [Path(h["doc_path"]).name for h in hits] == ["2.md"]
    pipe.index([str(write_md(docs / "last.md", "# last\n\nomega text.\n"))])
    assert pipe.events.count("optimize.done") == 2 and store.index_health()["fragments"] <= 2


def test_a_batch_in_which_nothing_happened_is_not_an_event(cfg, store, tmp_path):
    """A rescan of 5,900 unchanged files wrote 30 of them, and pushed every
    failure out of the recent ones."""
    write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "a.md", "# a\n\nalpha.\n")
    pipe = _pipe(cfg, store, tmp_path)
    pipe.rescan()
    pipe.rescan()
    assert pipe.events.count("index.rescan") == 2 and pipe.events.count("index.batch") == 1


def test_failures_are_attributed_to_their_batch(cfg, store, tmp_path, monkeypatch):
    # Three files, one failure in the MIDDLE batch — this discriminates a
    # per-batch slice (rep.failed[failed_before:]) from the full rep.failed
    # list, which a two-file case (failure only in the last batch) cannot.
    cfg["index"]["batch_cap"] = 1
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha.\n")
    b = write_md(r / "docs" / "b.md", "# b\n\nbeta.\n")
    c = write_md(r / "docs" / "c.md", "# c\n\ngamma.\n")
    ev = EventStore(tmp_path / "ev.db")
    pipe = IndexPipeline(Lanes(cfg), store, fake_models(cfg), cfg, ev)
    import mainframe.core.pipeline as pmod
    real = pmod.prepare_document

    def flaky(lf, *args, **kw):
        if lf.path.endswith("b.md"):
            from mainframe.core.indexer import DocFailure
            return DocFailure(doc_path=lf.path, error="boom")
        return real(lf, *args, **kw)
    monkeypatch.setattr(pmod, "prepare_document", flaky)
    rep = pipe.index([str(a), str(b), str(c)])
    assert rep.upserted_rows == 2 and rep.failed == [{"file": canonical(b), "error": "boom"}]
    assert rep.as_dict()["failed_count"] == 1 and canonical(b) not in store.ledger()
    batches = [e["detail"]["failed"] for e in reversed(ev.recent(10, kind="index.batch"))]
    assert batches == [[], [canonical(b)], []]                   # attributed to batch 2 only


def test_batches_respect_cap_for_files_and_deletions(cfg, store, tmp_path):
    cfg["index"]["batch_cap"] = 2
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    files = [write_md(r / "docs" / f"{i}.md", f"# {i}\n\ntext {i}.\n") for i in range(5)]
    ev = EventStore(tmp_path / "ev.db")
    pipe = IndexPipeline(Lanes(cfg), store, fake_models(cfg), cfg, ev)
    rep = pipe.index([str(f) for f in files])
    assert rep.batches == 3 and rep.upserted_rows == 5 and ev.count("index.batch") == 3
    for f in files:
        f.unlink()
    rep = pipe.index([str(f) for f in files])
    assert rep.deleted_docs == 5 and rep.batches == 3 and store.count_rows() == 0
    with pytest.raises(ValueError):
        cfg["index"]["batch_cap"] = 0
        IndexPipeline(Lanes(cfg), store, fake_models(cfg), cfg, ev)


def test_rescan_project_scope_and_rebuild(cfg, store, tmp_path):
    ra, rb = Path(cfg["paths"]["repos_dir"]) / "a", Path(cfg["paths"]["repos_dir"]) / "b"
    write_md(ra / "docs" / "a.md", "# a\n\nalpha.\n")
    write_md(rb / "docs" / "b.md", "# b\n\nbeta.\n")
    pipe = _pipe(cfg, store, tmp_path)
    assert pipe.rescan(project="a").upserted_rows == 1 and store.count_rows() == 1
    assert pipe.rescan().upserted_rows == 1 and store.count_rows() == 2
    (ra / "docs" / "a.md").unlink()
    # pruning is scoped to the requested project — a's vanished doc must
    # NOT be pruned by a rescan restricted to project b.
    rep_b = pipe.rescan(project="b")
    assert rep_b.upserted_rows == 0 and store.count_rows() == 2
    rep = pipe.rescan()
    assert rep.deleted_docs == 1 and store.count_rows() == 1
    assert pipe.rebuild().upserted_rows == 1 and store.count_rows() == 1


def test_ledger_is_scanned_once_and_maintained_in_memory(cfg, store, tmp_path, monkeypatch):
    """The daemon caches the ledger and updates it after each batch.
    index() and rescan() each loaded it, then _run() loaded it AGAIN — two full
    projected scans of the whole table per job, including the one-file job
    every capture fires."""
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha.\n")
    pipe = _pipe(cfg, store, tmp_path)
    calls, real = {"n": 0}, store.ledger

    def counting():
        calls["n"] += 1
        return real()
    monkeypatch.setattr(store, "ledger", counting)

    assert pipe.index([str(a)]).upserted_rows == 1
    assert pipe.index([str(a)]).unchanged == 1          # the CACHED ledger still knows the hash
    assert pipe.rescan().unchanged == 1
    assert calls["n"] == 1

    write_md(r / "docs" / "b.md", "# b\n\nbeta.\n")
    assert pipe.rebuild().upserted_rows == 2            # drop() resets the cache to {}
    assert calls["n"] == 1
    monkeypatch.undo()
    assert sorted(Path(p).name for p in store.ledger()) == ["a.md", "b.md"]


def test_rescan_prunes_docs_that_left_the_scope(cfg, store, tmp_path):
    """`vanished` was computed purely from file non-existence, so narrowing
    include_projects / widening exclude_projects left the dropped project's
    rows in the index forever — searchable, while status.scope reported the
    new narrower scope."""
    write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "a.md", "# a\n\nalpha.\n")
    write_md(Path(cfg["paths"]["repos_dir"]) / "q" / "docs" / "b.md", "# b\n\nbeta.\n")
    assert _pipe(cfg, store, tmp_path).rescan().upserted_rows == 2

    cfg["paths"]["exclude_projects"] = ["p"]
    scoped = _pipe(cfg, store, tmp_path)                # a fresh Lanes with the new scope
    rep = scoped.rescan(project="q")
    assert rep.deleted_docs == 0 and store.count_rows() == 2   # a scoped rescan stays in its prefix
    rep = scoped.rescan()
    assert rep.deleted_docs == 1
    assert [Path(p).name for p in store.ledger()] == ["b.md"]


def test_a_linked_dir_cannot_put_one_doc_in_both_todo_and_vanished(cfg, store, tmp_path):
    """The churn `Lanes._contained`'s classification fix prevents: a document
    that `knowledge_files()` yields but `resolve()` rejects lands in `todo`
    AND in `vanished`, so every rescan upserts and deletes it and calls
    `store.optimize()` — unbounded version growth from a stable corpus."""
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    write_md(r / "src" / "x.md", "# not knowledge\n")
    write_md(r / "docs" / "real.md", "# knowledge\n")
    link = r / "docs" / "vendor"
    link_dir(r / "src", link)

    pipe = _pipe(cfg, store, tmp_path)
    assert pipe.rescan().upserted_rows == 1
    versions = store.index_health()["versions"]
    for _ in range(3):
        rep = pipe.rescan()                      # an unchanged corpus, three times over
        assert rep.deleted_docs == 0 and rep.upserted_rows == 0 and rep.unchanged == 1
    assert store.count_rows() == 1
    assert store.index_health()["versions"] == versions      # nothing was written at all


def test_a_failed_ledger_scan_prunes_nothing_and_repairs_itself(cfg, store, tmp_path, monkeypatch):
    """`Store.ledger` swallowed every exception and returned {} — the same
    answer as a genuinely empty index — and the pipeline then CACHED that for
    the life of the process, so no ghost row could ever be pruned again.

    A failed scan now raises, the pipeline refuses to prune against a ledger it
    could not read, and the next run tries again."""
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha.\n")
    b = write_md(r / "docs" / "b.md", "# b\n\nbeta.\n")
    ev = EventStore(tmp_path / "ev.db")
    pipe = IndexPipeline(Lanes(cfg), store, fake_models(cfg), cfg, ev)
    assert pipe.rescan().upserted_rows == 2

    fresh = IndexPipeline(Lanes(cfg), store, fake_models(cfg), cfg, ev)   # a restart: no cached ledger
    monkeypatch.setattr(store, "_scan", _raises_scan)
    with pytest.raises(RuntimeError, match="scan boom"):
        store.ledger()
    assert fresh._ledger_view() == {} and fresh._ledger is None      # the failure is NOT cached
    assert fresh.ledger_degraded is True

    b.unlink()
    rep = fresh.rescan()
    assert rep.deleted_docs == 0 and rep.prune_skipped is True
    assert store.count_rows() == 2, "a ledger we could not read must not delete rows"
    assert ev.recent(1, kind="index.rescan")[0]["detail"]["prune_skipped"] is True

    monkeypatch.undo()
    rep = fresh.rescan()
    assert fresh.ledger_degraded is False and rep.prune_skipped is False
    assert rep.deleted_docs == 1 and [Path(p).name for p in store.ledger()] == [Path(a).name]


class _RecordingModels:
    """A `Models` stand-in that records every `invoke()` call instead of
    loading anything: `calls` collects the (role, operation) pairs it was
    given, in order. `invoke` still runs the operation against `embedder` so
    the pipeline sees real embeddings and behaves normally around the fake."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.calls = []

    def invoke(self, role, operation):
        self.calls.append((role, operation))
        return operation(self.embedder)


def test_unchanged_document_never_takes_the_model_lock(cfg, store, tmp_path):
    """The rescan win: `known_hash` is checked before any embedding call, so
    an unchanged file must never reach `Models.invoke` — today (pre-fix) it
    is invoked once per file regardless of whether anything changed."""
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha text here.\n")
    assert _pipe(cfg, store, tmp_path).index([str(a)]).upserted_rows == 1

    recording = _RecordingModels(FakeEmbedder(dim=64))
    pipe = IndexPipeline(Lanes(cfg), store, recording, cfg, EventStore(tmp_path / "ev2.db"))
    rep = pipe.index([str(a)])

    assert rep.unchanged == 1
    assert recording.calls == []


def test_only_the_embedding_runs_under_the_lock(cfg, store, tmp_path):
    """The locked operation is the embed call and nothing else: chunking and
    contextualizing happen OUTSIDE `Models.invoke`, and what invoke receives,
    run against any embedder, returns exactly that embedder's vectors for the
    texts it embedded."""
    cfg["contextual"]["enabled"] = True
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha text here.\n")
    log = []

    class LoggingContextualizer:
        enabled = True

        def contextualize(self, doc, chunks):
            log.append("contextualize")
            return [""] * len(chunks)

    class _LoggingRecordingModels(_RecordingModels):
        def invoke(self, role, operation):
            log.append("invoke")
            return super().invoke(role, operation)

    class SpyEmbedder(FakeEmbedder):
        def __init__(self, dim=64):
            super().__init__(dim)
            self.embed_calls = []

        def embed(self, texts):
            self.embed_calls.append(list(texts))
            return super().embed(texts)

    recording = _LoggingRecordingModels(FakeEmbedder(dim=64))
    pipe = IndexPipeline(Lanes(cfg), store, recording, cfg, EventStore(tmp_path / "ev2.db"))
    pipe._contextualizer = LoggingContextualizer()

    rep = pipe.index([str(a)])

    assert rep.upserted_rows == 1
    assert log == ["contextualize", "invoke"]
    assert len(recording.calls) == 1
    role, operation = recording.calls[0]
    assert role == "embedder"

    spy = SpyEmbedder(dim=64)
    result = operation(spy)
    assert spy.embed_calls, "the locked operation must call embedder.embed(texts)"
    assert result == spy.embed(spy.embed_calls[0])   # a pure fn of texts: re-embedding matches


def _flaky_models(cfg, exc, fail_on):
    """A registry whose FIRST embedder raises `exc` once, from the embed of the
    chunk containing `fail_on`. Only that instance is sick, so RELOADING is the
    only thing that can make the batch finish — which is exactly the claim
    under test."""
    from v2.conftest import FakeEmbedder

    loads = []

    class Flaky(FakeEmbedder):
        def __init__(self, sick):
            super().__init__(dim=64)
            self.sick = sick

        def embed(self, texts):
            if self.sick and any(fail_on in t for t in texts):
                self.sick = False
                raise exc
            return super().embed(texts)

    def _load(_cfg):
        loads.append(1)
        return Flaky(sick=len(loads) == 1)

    return fake_models(cfg, embedder_factory=_load), loads


def test_a_device_fault_mid_batch_reloads_and_the_batch_completes(cfg, store, tmp_path):
    """THE claim this branch makes: models heal at the point of failure.

    It was false on the index path. `prepare_document` turned every exception
    into a `DocFailure`, so a dead CUDA context never reached `Models.invoke`,
    nothing reloaded, and the job SUCCEEDED with every file marked failed —
    after `take_paths` had already consumed them. The daemon then indexed
    nothing until a human read `rep.failed`."""
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha text here.\n")
    b = write_md(r / "docs" / "b.md", "# b\n\nbeta text here.\n")
    models, loads = _flaky_models(cfg, RuntimeError("CUDA error: unknown error"), "alpha")
    pipe = IndexPipeline(Lanes(cfg), store, models, cfg, EventStore(tmp_path / "ev.db"))

    rep = pipe.index([str(a), str(b)])
    assert len(loads) == 2, "the fault never reached invoke, so nothing reloaded"
    assert rep.failed == [] and rep.upserted_rows == 2
    assert store.ledger().keys() == {canonical(a), canonical(b)}


def test_an_ordinary_embed_failure_still_only_costs_its_own_document(cfg, store, tmp_path):
    """The other direction: a per-document fault must NOT reload the model or
    fail the batch — its neighbours are still indexed and it alone is reported."""
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha text here.\n")
    b = write_md(r / "docs" / "b.md", "# b\n\nbeta text here.\n")
    models, loads = _flaky_models(cfg, ValueError("token id out of range"), "alpha")
    pipe = IndexPipeline(Lanes(cfg), store, models, cfg, EventStore(tmp_path / "ev.db"))

    rep = pipe.index([str(a), str(b)])
    assert len(loads) == 1, "an ordinary document error cost a two-minute model reload"
    assert [f["file"] for f in rep.failed] == [canonical(a)]
    assert "token id out of range" in rep.failed[0]["error"]
    assert rep.upserted_rows == 1 and store.ledger().keys() == {canonical(b)}


def test_a_model_load_failure_fails_the_job_not_the_document(cfg, store, tmp_path):
    """`Models._get` failing means the registry could not resolve a model at
    ALL — that is a whole-run problem, not one document's, exactly like a
    device fault that survives reload. It must propagate out of `index()` (so
    `Mainframe.submit`'s retry/requeue machinery sees it and restores the
    paths) rather than becoming a per-document `DocFailure` that lets the run
    "succeed" while silently marking every file failed and erasing the
    ledger's evidence that anything went wrong.

    This is the scenario `tests/v2/test_daemon.py::test_healthz_never_touches_
    models` exercises through the daemon; this test exercises it directly
    through the pipeline, including the OOM case `is_device_failure` is
    documented to exclude — the one case a reload genuinely cannot fix."""
    from mainframe.core.device import ModelUnavailable

    r = Path(cfg["paths"]["repos_dir"]) / "p"
    a = write_md(r / "docs" / "a.md", "# a\n\nalpha text here.\n")

    for message in ("no weights on disk", "CUDA out of memory"):
        def _dead_factory(_cfg, message=message):
            raise RuntimeError(message)
        models = fake_models(cfg, embedder_factory=_dead_factory)
        pipe = IndexPipeline(Lanes(cfg), store, models, cfg, EventStore(tmp_path / "ev.db"))

        with pytest.raises(ModelUnavailable, match=message):
            pipe.index([str(a)])
        assert store.ledger() == {}, "a load failure must not look like a successfully-processed file"


def test_rescan_skips_prune_when_root_is_missing(cfg, store, tmp_path):
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    write_md(r / "docs" / "a.md", "# a\n\nalpha.\n")
    ev = EventStore(tmp_path / "ev.db")
    pipe = IndexPipeline(Lanes(cfg), store, fake_models(cfg), cfg, ev)
    pipe.rescan()
    assert store.count_rows() == 1
    shutil.rmtree(cfg["paths"]["repos_dir"])
    pipe.rescan()
    assert store.count_rows() == 1                            # an absent root must not wipe the index
    events = ev.recent(1, kind="index.rescan")
    assert events[0]["detail"]["prune_skipped"] is True


def _delete_when_read(monkeypatch, target):
    """Make the file disappear after the pipeline has resolved its lane."""
    original = Path.read_text
    target = canonical(target)

    def read_then_delete(path, *args, **kwargs):
        if canonical(path) == target:
            path.unlink()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_then_delete)


def test_index_deletion_during_prepare_removes_an_indexed_document(cfg, store, tmp_path, monkeypatch):
    """Exercise the resolve → read TOCTOU through IndexPipeline, not a fake result."""
    path = write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "race.md", "# race\n\ncontent\n")
    pipe = _pipe(cfg, store, tmp_path)
    assert pipe.index([str(path)]).upserted_rows == 1

    _delete_when_read(monkeypatch, path)
    report = pipe.index([str(path)])

    assert report.failed == [] and report.deleted_docs == 1
    assert store.count_rows() == 0 and store.ledger() == {}


def test_index_deletion_during_prepare_skips_an_unindexed_document(cfg, store, tmp_path, monkeypatch):
    path = write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "race.md", "# race\n\ncontent\n")
    pipe = _pipe(cfg, store, tmp_path)

    _delete_when_read(monkeypatch, path)
    report = pipe.index([str(path)])

    assert report.failed == [] and report.deleted_docs == 0 and report.upserted_rows == 0
    assert store.count_rows() == 0


def test_index_keeps_an_indexed_document_on_a_real_read_failure(cfg, store, tmp_path, monkeypatch):
    path = write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "locked.md", "# locked\n\ncontent\n")
    pipe = _pipe(cfg, store, tmp_path)
    assert pipe.index([str(path)]).upserted_rows == 1
    original = Path.read_text

    def denied(read_path, *args, **kwargs):
        if canonical(read_path) == canonical(path):
            raise PermissionError("synthetic denied read")
        return original(read_path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    report = pipe.index([str(path)])

    assert report.deleted_docs == 0 and len(report.failed) == 1
    assert "synthetic denied read" in report.failed[0]["error"]
    assert store.count_rows() == 1


def test_vanished_prepare_does_not_prune_when_ledger_is_degraded(cfg, store, tmp_path, monkeypatch):
    path = write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "race.md", "# race\n\ncontent\n")
    assert _pipe(cfg, store, tmp_path).index([str(path)]).upserted_rows == 1
    pipe = _pipe(cfg, store, tmp_path)  # no cached ledger: make its scan fail
    monkeypatch.setattr(store, "_scan", _raises_scan)
    _delete_when_read(monkeypatch, path)

    report = pipe.index([str(path)])

    assert report.prune_skipped is True and report.deleted_docs == 0
    assert store.count_rows() == 1


def test_vanished_prepare_does_not_prune_when_root_disappears_after_enumeration(cfg, store, tmp_path, monkeypatch):
    """A populated ledger must still honor rescan's root-unavailable guard."""
    repos = Path(cfg["paths"]["repos_dir"])
    path = write_md(repos / "p" / "docs" / "race.md", "# race\n\ncontent\n")
    assert _pipe(cfg, store, tmp_path).index([str(path)]).upserted_rows == 1
    pipe = _pipe(cfg, store, tmp_path)
    original = pipe.lanes.all_files

    def enumerate_then_remove_root():
        files = original()
        shutil.rmtree(repos)
        return files

    monkeypatch.setattr(pipe.lanes, "all_files", enumerate_then_remove_root)
    report = pipe.rescan()

    assert report.prune_skipped is True and report.deleted_docs == 0
    assert store.count_rows() == 1


# ---- a rescan heals capture rows that predate their published kind ----

_DECISION = "---\ntype: decision\nproject: p\n---\n# T\n\n## Summary\n{body}\n"


def _kinds(store) -> dict:
    df = store._scan(["doc_path", "source_type"])
    return {p: set(df[df["doc_path"] == p]["source_type"]) for p in set(df["doc_path"])}


def _session_era_capture(cfg, store, tmp_path, monkeypatch, body="healme body text here."):
    """Index a `type: decision` capture while nothing is published, so its rows say `session`."""
    cap = write_md(Lanes(cfg).capture_dir("p") / "2026-01-01-000000-ab12cd34-ef56ab78.md",
                   _DECISION.format(body=body))
    with monkeypatch.context() as m:
        m.setattr("mainframe.core.classify.PUBLISHED_KINDS", frozenset())
        assert _pipe(cfg, store, tmp_path).index([str(cap)]).upserted_rows > 0
    assert _kinds(store) == {canonical(cap): {"session"}}
    return cap


def test_a_rescan_reindexes_a_capture_whose_rows_predate_its_kind(cfg, store, tmp_path, monkeypatch):
    cap = _session_era_capture(cfg, store, tmp_path, monkeypatch)
    calls = _counting_embeds(monkeypatch)
    pipe = _pipe(cfg, store, tmp_path)
    rep = pipe.rescan()
    assert rep.unchanged == 0 and rep.upserted_rows > 0 and not rep.failed
    assert _kinds(store) == {canonical(cap): {"decision"}}
    assert len(calls) == 1
    keys = list(store._scan(["chunk_key"])["chunk_key"])
    assert len(keys) == len(set(keys)) == store.count_rows()
    assert pipe.rescan().unchanged == 1 and len(calls) == 1          # healed: nothing embeds again


def test_session_capture_paths_lists_only_session_capture_rows(cfg, store, tmp_path, monkeypatch):
    """Pin: no table and an emptied table answer [], a populated one only its session captures."""
    assert store.session_capture_paths() == []
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    doc = write_md(r / "docs" / "k.md", "# k\n\nknowledge text.\n")
    pipe = _pipe(cfg, store, tmp_path)
    pipe.index([str(doc)])
    doc.write_text("   \n", encoding="utf-8")                  # rows go, the table stays
    pipe.index([str(doc)])
    assert store.count_rows() == 0 and store.session_capture_paths() == []
    legacy = _session_era_capture(cfg, store, tmp_path, monkeypatch)
    published = write_md(Lanes(cfg).capture_dir("p") / "2026-01-02-000000-ab12cd34-ef56ab79.md",
                         _DECISION.format(body="already published body."))
    doc.write_text("# k\n\nknowledge text again.\n", encoding="utf-8")
    pipe.index([str(published), str(doc)])
    assert _kinds(store)[canonical(published)] == {"decision"}
    assert store.session_capture_paths() == [canonical(legacy)]


def test_a_watcher_run_does_not_heal(cfg, store, tmp_path, monkeypatch):
    """Pin: only the periodic rescan reclassifies; index() trusts the ledger."""
    cap = _session_era_capture(cfg, store, tmp_path, monkeypatch)
    other = write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "o.md", "# o\n\nunrelated text.\n")
    pipe = _pipe(cfg, store, tmp_path)
    assert pipe.index([str(other)]).upserted_rows == 1
    assert pipe.index([str(cap)]).unchanged == 1
    assert _kinds(store)[canonical(cap)] == {"session"} and canonical(cap) in store.ledger()


def test_a_failed_reclassification_scan_forces_nothing_and_prunes_on(cfg, store, tmp_path, monkeypatch):
    cap = _session_era_capture(cfg, store, tmp_path, monkeypatch)       # a legacy `session` row set
    r = Path(cfg["paths"]["repos_dir"]) / "p"
    gone = write_md(r / "docs" / "gone.md", "# gone\n\nvanishing text.\n")
    write_md(r / "docs" / "kept.md", "# kept\n\nstays put.\n")
    pipe = _pipe(cfg, store, tmp_path)
    with monkeypatch.context() as m:
        m.setattr(store, "session_capture_paths", _raises_scan)
        assert pipe.rescan().upserted_rows == 2                          # the docs; the capture is not forced
        gone.unlink()
        calls = _counting_embeds(m)
        rep = pipe.rescan()
        assert rep.prune_skipped is False and rep.deleted_docs == 1 and not rep.failed
        assert calls == [] and _kinds(store)[canonical(cap)] == {"session"}       # forced nothing
        assert pipe.ledger_degraded is False
        assert set(store.ledger()) == {canonical(r / "docs" / "kept.md"), canonical(cap)}
    rep = pipe.rescan()                                                  # scan restored: the next rescan heals
    assert not rep.failed and _kinds(store)[canonical(cap)] == {"decision"}


def test_a_forced_doc_that_fails_keeps_its_rows_and_heals_next_rescan(cfg, store, tmp_path, monkeypatch):
    cap = _session_era_capture(cfg, store, tmp_path, monkeypatch, body="flaky body text here.")
    _embed_fails_once_on(monkeypatch, "flaky body")
    pipe = _pipe(cfg, store, tmp_path)
    rep = pipe.rescan()
    assert [f["file"] for f in rep.failed] == [canonical(cap)] and "synthetic embed failure" in rep.failed[0]["error"]
    assert _kinds(store) == {canonical(cap): {"session"}} and canonical(cap) in store.ledger()
    rep = pipe.rescan()
    assert not rep.failed and _kinds(store) == {canonical(cap): {"decision"}}


# ---- retraction: a capture moved into quarantine/ leaves the index ----

def _retractable(cfg, store, tmp_path, project="p"):
    """A published capture plus a knowledge doc, indexed; returns (pipe, capture, doc)."""
    cap = write_md(Lanes(cfg).capture_dir(project) / "2026-01-01-000000-ab12cd34-ef56ab78.md",
                   _DECISION.format(body="retract body text here."))
    doc = write_md(Path(cfg["paths"]["repos_dir"]) / project / "docs" / "k.md", "# k\n\nknowledge text.\n")
    pipe = _pipe(cfg, store, tmp_path)
    assert pipe.rescan().failed == []
    assert canonical(cap) in pipe._ledger_view() and canonical(doc) in pipe._ledger_view()
    return pipe, cap, doc


def _retract(lanes, cap, project="p"):
    q = lanes.capture_dir(project) / "quarantine"
    q.mkdir(parents=True, exist_ok=True)
    return Path(shutil.move(str(cap), str(q / cap.name)))


def _search_paths(store, fake_embedder, include_captures):
    store.optimize()
    res = store.search(fake_embedder.embed_query("retract body text"), top_k=10, include_captures=include_captures,
                       query_text="retract body text")
    return {r["doc_path"] for r in res}


def test_a_project_rescan_prunes_the_projects_retracted_capture(cfg, store, fake_embedder, tmp_path):
    pipe, cap, doc = _retractable(cfg, store, tmp_path)
    assert canonical(cap) in _search_paths(store, fake_embedder, False)         # published: a default search finds it
    _retract(pipe.lanes, cap)
    rep = pipe.rescan("p")
    assert rep.deleted_docs == 1
    assert set(store.ledger()) == {canonical(doc)}
    for include in (False, True):
        assert canonical(cap) not in _search_paths(store, fake_embedder, include)


def test_a_rescan_of_another_project_leaves_a_retracted_capture_alone(cfg, store, tmp_path):
    """Pin: isolation holds before and after the prune covers captures."""
    pipe, cap, doc = _retractable(cfg, store, tmp_path)
    _retract(pipe.lanes, cap)
    assert pipe.rescan("q").deleted_docs == 0
    assert {canonical(cap), canonical(doc)} <= set(store.ledger())


def test_indexing_the_old_path_of_a_moved_capture_deletes_its_rows(cfg, store, tmp_path):
    """Pin: the watcher delivers a move's old path; index() sees it gone and deletes."""
    pipe, cap, doc = _retractable(cfg, store, tmp_path)
    _retract(pipe.lanes, cap)
    assert pipe.index([str(cap)]).deleted_docs == 1
    assert set(store.ledger()) == {canonical(doc)}


@pytest.mark.parametrize("project", ["p", None])
def test_a_missing_repos_dir_still_prunes_a_retracted_capture(cfg, store, tmp_path, project):
    """Captures live under mainframe_dir, so an unmounted repos_dir says nothing
    about them: only the knowledge rows are kept (public #79)."""
    pipe, cap, doc = _retractable(cfg, store, tmp_path)
    _retract(pipe.lanes, cap)
    shutil.rmtree(cfg["paths"]["repos_dir"])
    rep = pipe.rescan(project)
    assert rep.prune_skipped is True and rep.deleted_docs == 1
    assert set(store.ledger()) == {canonical(doc)}


def test_a_missing_repos_dir_prunes_a_capture_that_vanished_at_prepare(cfg, store, tmp_path, monkeypatch):
    """The prepare-time guard is per root too: a capture deleted between
    enumeration and read is pruned, the unavailable root's knowledge is not."""
    pipe, cap, doc = _retractable(cfg, store, tmp_path)
    original = pipe.lanes.all_files

    def enumerate_then_delete():
        files = original()
        cap.unlink()
        shutil.rmtree(cfg["paths"]["repos_dir"])
        return files

    monkeypatch.setattr(pipe.lanes, "all_files", enumerate_then_delete)
    rep = pipe.rescan()
    assert rep.prune_skipped is True and rep.deleted_docs == 1
    assert set(store.ledger()) == {canonical(doc)}


def test_a_rescan_of_another_project_does_not_heal_this_projects_capture(cfg, store, tmp_path, monkeypatch):
    """Pin: _reclassify's project prefix keeps rescan("q") from re-embedding p's capture."""
    cap = _session_era_capture(cfg, store, tmp_path, monkeypatch)
    calls = _counting_embeds(monkeypatch)
    pipe = _pipe(cfg, store, tmp_path)
    pipe.rescan("q")
    assert calls == [] and _kinds(store) == {canonical(cap): {"session"}}
    pipe.rescan("p")
    assert len(calls) == 1 and _kinds(store) == {canonical(cap): {"decision"}}


# ---- a rescan repairs chunks written by an older chunker, once per revision (#80) ----

_PROSE = "Install the tool by following the numbered steps below, then confirm the version it reports.\n"
_FENCED = f"# Setup\n\n{_PROSE}\n```bash\n# install deps\npip install foo\n```\n\nAfterwards, run the smoke test.\n"
_PLAIN = f"# Usage\n\n{_PROSE}\nRun the tool with no arguments to see its help text.\n"


def _headings(store) -> dict:
    df = store._scan(["doc_path", "heading"])
    return {p: sorted(set(df[df["doc_path"] == p]["heading"])) for p in set(df["doc_path"])}


def _index_with_the_old_chunker(cfg, store, tmp_path, monkeypatch, *files):
    """Index `files` as revision 1 did: a '#' line in a fence still split the section."""
    from mainframe.core.chunker import HEADING_RE
    with monkeypatch.context() as m:
        m.setattr("mainframe.core.chunker._find_headings", lambda text, blocks: list(HEADING_RE.finditer(text)))
        assert _pipe(cfg, store, tmp_path).index([str(f) for f in files]).upserted_rows > 0
    _legacy_marker(store)


def _legacy_marker(store):
    """A new table records the current revision; an index from before the field existed has none."""
    marker = json.loads(store._marker_path().read_text(encoding="utf-8"))
    marker.pop("chunker_revision", None)
    store._marker_path().write_text(json.dumps(marker), encoding="utf-8")
    assert store.chunker_revision() == 1


def _spy_comparison(monkeypatch, store) -> list:
    """Record every call to the comparison's two helpers."""
    from mainframe.core import pipeline as pipeline_module
    calls = []
    real_layouts, real_chunk = store.chunk_layouts, pipeline_module.chunk_document

    def chunk_layouts():
        calls.append("chunk_layouts")
        return real_layouts()

    def chunk_document(*a, **kw):
        calls.append("chunk_document")
        return real_chunk(*a, **kw)
    monkeypatch.setattr(store, "chunk_layouts", chunk_layouts)
    monkeypatch.setattr(pipeline_module, "chunk_document", chunk_document)
    return calls


def _counting_embeds(monkeypatch) -> list:
    calls = []
    real = FakeEmbedder.embed

    def counting(self, texts, *a, **kw):
        calls.append(list(texts))
        return real(self, texts, *a, **kw)
    monkeypatch.setattr(FakeEmbedder, "embed", counting)
    return calls


def _embed_fails_once_on(monkeypatch, marker: str):
    """The first embed of a text carrying `marker` raises; every other call is real."""
    real = FakeEmbedder.embed
    armed = [True]

    def flaky(self, texts, *a, **kw):
        if armed and any(marker in t for t in texts):
            armed.clear()
            raise RuntimeError("synthetic embed failure")
        return real(self, texts, *a, **kw)
    monkeypatch.setattr(FakeEmbedder, "embed", flaky)


def _two_docs_under_the_old_chunker(cfg, store, tmp_path, monkeypatch):
    r = Path(cfg["paths"]["repos_dir"]) / "p" / "docs"
    fenced, plain = write_md(r / "fenced.md", _FENCED), write_md(r / "plain.md", _PLAIN)
    _index_with_the_old_chunker(cfg, store, tmp_path, monkeypatch, fenced, plain)
    assert _headings(store) == {canonical(fenced): ["Setup", "install deps"], canonical(plain): ["Usage"]}
    return fenced, plain


def test_a_full_rescan_rechunks_only_the_docs_the_new_chunker_reads_differently(cfg, store, tmp_path, monkeypatch):
    from mainframe.core.chunker import CHUNKER_REVISION
    fenced, plain = _two_docs_under_the_old_chunker(cfg, store, tmp_path, monkeypatch)
    calls = _counting_embeds(monkeypatch)
    pipe = _pipe(cfg, store, tmp_path)
    rep = pipe.rescan()
    assert not rep.failed and rep.unchanged == 1 and len(calls) == 1
    assert any("pip install foo" in t for t in calls[0])
    assert _headings(store)[canonical(fenced)] == ["Setup"] and _headings(store)[canonical(plain)] == ["Usage"]
    assert store.chunker_revision() == CHUNKER_REVISION
    keys = list(store._scan(["chunk_key"])["chunk_key"])
    assert len(keys) == len(set(keys)) == store.count_rows()
    compared = _spy_comparison(monkeypatch, store)
    assert pipe.rescan().unchanged == 2 and len(calls) == 1               # recorded: nothing embeds again
    assert compared == []                                                 # ...and the comparison itself was skipped


def test_a_capture_is_repaired_with_the_knowledge_docs(cfg, store, tmp_path, monkeypatch):
    cap = write_md(Lanes(cfg).capture_dir("p") / "2026-01-01-000000-ab12cd34-ef56ab78.md",
                   _DECISION.format(body=f"{_PROSE}\n```bash\n# install deps\npip install foo\n```\n"))
    _index_with_the_old_chunker(cfg, store, tmp_path, monkeypatch, cap)
    assert "install deps" in _headings(store)[canonical(cap)]
    calls = _counting_embeds(monkeypatch)
    rep = _pipe(cfg, store, tmp_path).rescan()
    assert not rep.failed and len(calls) == 1 and "install deps" not in _headings(store)[canonical(cap)]


def test_a_document_the_new_chunker_reads_the_same_embeds_nothing_and_records_the_revision(
        cfg, store, tmp_path, monkeypatch):
    """The comparison shares the indexer's frontmatter handling and offsets: with
    strip_frontmatter on, a unified chunker sees no difference."""
    from mainframe.core.chunker import CHUNKER_REVISION
    cfg["chunker"]["strip_frontmatter"] = True
    doc = write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "fm.md", "---\ntitle: t\n---\n" + _PLAIN)
    assert _pipe(cfg, store, tmp_path).index([str(doc)]).upserted_rows > 0
    _legacy_marker(store)
    calls = _counting_embeds(monkeypatch)
    rep = _pipe(cfg, store, tmp_path).rescan()
    assert rep.unchanged == 1 and calls == [] and store.chunker_revision() == CHUNKER_REVISION


def test_a_project_rescan_and_a_watcher_run_never_compare(cfg, store, tmp_path, monkeypatch):
    from mainframe.core.chunker import CHUNKER_REVISION
    fenced, _plain = _two_docs_under_the_old_chunker(cfg, store, tmp_path, monkeypatch)
    calls = _counting_embeds(monkeypatch)
    pipe = _pipe(cfg, store, tmp_path)
    assert pipe.rescan("p").unchanged == 2 and pipe.index([str(fenced)]).unchanged == 1
    assert calls == [] and store.chunker_revision() == 1
    assert "install deps" in _headings(store)[canonical(fenced)]
    pipe.rescan()
    assert len(calls) == 1 and store.chunker_revision() == CHUNKER_REVISION


def test_a_failed_comparison_scan_forces_nothing_keeps_the_revision_and_prunes_on(cfg, store, tmp_path, monkeypatch):
    from mainframe.core.chunker import CHUNKER_REVISION
    fenced, plain = _two_docs_under_the_old_chunker(cfg, store, tmp_path, monkeypatch)
    calls = _counting_embeds(monkeypatch)
    pipe = _pipe(cfg, store, tmp_path)
    with monkeypatch.context() as m:
        m.setattr(store, "chunk_layouts", _raises_scan)
        plain.unlink()
        rep = pipe.rescan()
        assert not rep.failed and rep.deleted_docs == 1 and rep.prune_skipped is False
        assert calls == [] and store.chunker_revision() == 1
    assert not pipe.rescan().failed and len(calls) == 1                   # scan restored: the next rescan repairs
    assert store.chunker_revision() == CHUNKER_REVISION and _headings(store)[canonical(fenced)] == ["Setup"]


def test_a_forced_doc_that_fails_leaves_the_revision_unrecorded_and_retries(cfg, store, tmp_path, monkeypatch):
    from mainframe.core.chunker import CHUNKER_REVISION
    fenced, _plain = _two_docs_under_the_old_chunker(cfg, store, tmp_path, monkeypatch)
    _embed_fails_once_on(monkeypatch, "pip install foo")
    pipe = _pipe(cfg, store, tmp_path)
    rep = pipe.rescan()
    assert [f["file"] for f in rep.failed] == [canonical(fenced)]
    assert store.chunker_revision() == 1 and "install deps" in _headings(store)[canonical(fenced)]   # old rows survive
    assert not pipe.rescan().failed
    assert store.chunker_revision() == CHUNKER_REVISION and _headings(store)[canonical(fenced)] == ["Setup"]


def test_a_doc_that_could_not_be_compared_keeps_the_revision_unrecorded_until_it_can(cfg, store, tmp_path, monkeypatch):
    """Its unchanged hash would otherwise skip repair forever."""
    from mainframe.core import pipeline as pipeline_module
    from mainframe.core.chunker import CHUNKER_REVISION
    fenced, plain = _two_docs_under_the_old_chunker(cfg, store, tmp_path, monkeypatch)
    real = pipeline_module.chunk_document

    def broken(lf, text, cfg_):
        if lf.path == canonical(fenced):
            raise RuntimeError("synthetic chunk failure")
        return real(lf, text, cfg_)
    pipe = _pipe(cfg, store, tmp_path)
    with monkeypatch.context() as m:
        m.setattr(pipeline_module, "chunk_document", broken)
        assert not pipe.rescan().failed
    assert store.chunker_revision() == 1 and "install deps" in _headings(store)[canonical(fenced)]
    calls = _counting_embeds(monkeypatch)
    assert not pipe.rescan().failed and len(calls) == 1                   # the error is gone: repaired
    assert store.chunker_revision() == CHUNKER_REVISION and _headings(store)[canonical(fenced)] == ["Setup"]


def test_an_unavailable_repos_root_compares_nothing_and_records_nothing(cfg, store, tmp_path, monkeypatch):
    """Its rows are kept but never examined, so the revision cannot advance."""
    from mainframe.core.chunker import CHUNKER_REVISION
    fenced, _plain = _two_docs_under_the_old_chunker(cfg, store, tmp_path, monkeypatch)
    compared = _spy_comparison(monkeypatch, store)
    pipe = _pipe(cfg, store, tmp_path)
    shutil.move(cfg["paths"]["repos_dir"], str(tmp_path / "away"))
    rep = pipe.rescan()
    assert rep.prune_skipped is True and compared == [] and store.chunker_revision() == 1
    shutil.move(str(tmp_path / "away"), cfg["paths"]["repos_dir"])
    assert not pipe.rescan().failed
    assert store.chunker_revision() == CHUNKER_REVISION and _headings(store)[canonical(fenced)] == ["Setup"]


def test_the_comparison_counts_toward_the_runs_seconds(cfg, store, tmp_path, monkeypatch):
    _two_docs_under_the_old_chunker(cfg, store, tmp_path, monkeypatch)
    real = store.chunk_layouts
    skew = [0.0]

    def slow():
        skew[0] += 100.0                    # the comparison "takes" 100 s on the pipeline's clock
        return real()
    monkeypatch.setattr(store, "chunk_layouts", slow)
    monkeypatch.setattr("mainframe.core.pipeline.time",
                        types.SimpleNamespace(monotonic=lambda: time.monotonic() + skew[0]))
    pipe = _pipe(cfg, store, tmp_path)
    rep = pipe.rescan()
    assert rep.seconds >= 100 and pipe.last_run["seconds"] >= 100
