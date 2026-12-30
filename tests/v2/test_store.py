import logging
from datetime import datetime, timedelta

import pytest

from mainframe.core.paths import chunk_key, doc_id
from mainframe.core.indexer import DocRows
from mainframe.core.store import Store, optimize_due
from v2.helpers import _rows


def test_upsert_batch_is_one_version(store, fake_embedder):
    before = len(store.table.list_versions())
    a = _rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha one", "alpha two"])
    b = _rows(fake_embedder, "c:/r/p/docs/b.md", ["beta one"])
    res = store.upsert_batch([a, b])
    assert res.upserted_rows == 3
    assert len(store.table.list_versions()) == before + 1
    assert store.ledger() == {"c:/r/p/docs/a.md": "fh1", "c:/r/p/docs/b.md": "fh1"}


def test_shrinking_doc_deletes_only_its_stale_keys(store, fake_embedder):
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["a0", "a1", "a2"]),
                        _rows(fake_embedder, "c:/r/p/docs/b.md", ["b0", "b1"])])
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["a0", "a1x"], file_hash="fh2")])
    df = store._scan(["doc_path", "chunk_index", "text"]).sort_values(["doc_path", "chunk_index"])
    assert df[df.doc_path.str.endswith("a.md")]["text"].tolist() == ["a0", "a1x"]
    assert df[df.doc_path.str.endswith("b.md")]["text"].tolist() == ["b0", "b1"]  # untouched
    assert store.ledger()["c:/r/p/docs/a.md"] == "fh2"


def test_doc_emptied_and_doc_deleted(store, fake_embedder):
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["a0"]),
                        _rows(fake_embedder, "c:/r/p/docs/b.md", ["b0"])])
    empty_a = DocRows(doc_id=doc_id("c:/r/p/docs/a.md"), doc_path="c:/r/p/docs/a.md", rows=[])
    store.upsert_batch([empty_a], deleted_doc_ids=[doc_id("c:/r/p/docs/b.md")])
    assert store.ledger() == {} and store.count_rows() == 0


def test_failed_doc_is_simply_absent_from_batch(store, fake_embedder):
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["a0", "a1"])])
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/b.md", ["b0"])])  # a not in batch
    assert store.ledger()["c:/r/p/docs/a.md"] == "fh1" and store.count_rows() == 3


def test_upsert_wins_over_stale_delete_of_same_doc(store, fake_embedder):
    """A doc present in both `docs` and `deleted_doc_ids` in the same batch must
    survive — it was just upserted, so a stale delete request for it must not
    silently drop its rows."""
    a = _rows(fake_embedder, "c:/r/p/docs/a.md", ["a0", "a1"])
    res = store.upsert_batch([a], deleted_doc_ids=[a.doc_id])
    assert res.upserted_rows == 2 and res.deleted_docs == 0
    assert store.ledger() == {"c:/r/p/docs/a.md": "fh1"}
    assert store.count_rows() == 2


def test_search_excludes_captures_by_default_and_is_stably_ordered(store, fake_embedder):
    store.upsert_batch([
        _rows(fake_embedder, "c:/r/p/docs/z.md", ["qwen reranker hybrid search"]),
        _rows(fake_embedder, "c:/r/p/docs/a.md", ["qwen reranker hybrid search"]),  # identical text
        _rows(fake_embedder, "c:/cap/p/x.md", ["qwen reranker hybrid search"], lane="capture", source_type="session"),
    ])
    store.optimize()
    q = fake_embedder.embed_query("qwen reranker")
    res = store.search(q, top_k=10, query_text="qwen reranker")
    assert {r["lane"] for r in res} == {"knowledge"}
    # equal scores -> tie broken by doc_path then chunk_index (a.md before z.md)
    assert [r["doc_path"] for r in res][:2] == ["c:/r/p/docs/a.md", "c:/r/p/docs/z.md"]
    assert all("vector" not in r for r in res)  # the vector column is dropped before to_dict
    res_all = store.search(q, top_k=10, include_captures=True, query_text="qwen reranker")
    assert any(r["lane"] == "capture" for r in res_all)
    assert all("vector" not in r for r in res_all)


def test_default_search_keeps_published_capture_rows_and_drops_the_rest(store, fake_embedder):
    store.upsert_batch([
        _rows(fake_embedder, "c:/cap/p/s.md", ["qwen reranker hybrid search"], lane="capture", source_type="session"),
        _rows(fake_embedder, "c:/cap/p/d.md", ["qwen reranker hybrid search"], lane="capture", source_type="decision"),
        _rows(fake_embedder, "c:/cap/p/n.md", ["qwen reranker hybrid search"], lane="capture", source_type="note"),
        _rows(fake_embedder, "c:/cap/p/x.md", ["qwen reranker hybrid search"], lane="capture", source_type="unheard-of"),
    ])
    store.optimize()
    q = fake_embedder.embed_query("qwen reranker")
    res = store.search(q, top_k=10, query_text="qwen reranker")
    assert sorted(r["doc_path"] for r in res) == ["c:/cap/p/d.md", "c:/cap/p/n.md"]


def test_optimize_still_ensures_indexes_when_compaction_fails(store, fake_embedder, monkeypatch):
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha"])])

    def raising_optimize(*args, **kwargs):
        raise RuntimeError("compaction boom")

    monkeypatch.setattr(type(store.table), "optimize", raising_optimize)
    assert store.optimize() is False
    cols = {tuple(getattr(i, "columns", [])) for i in store.table.list_indices()}
    assert ("chunk_key",) in cols and ("text",) in cols
    h = store.index_health()
    idx_cols = {tuple(i["columns"]) for i in h["indexes"]}
    assert ("chunk_key",) in idx_cols and ("text",) in idx_cols


def test_optimize_creates_indexes_and_health_reports(store, fake_embedder):
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha"])])
    store.optimize()
    kinds = {tuple(getattr(i, "columns", [])) for i in store.table.list_indices()}
    assert ("text",) in kinds and ("chunk_key",) in kinds
    h = store.index_health()
    assert h["rows"] == 1 and h["versions"] >= 1 and h["fragments"] >= 1


def test_key_lookup_uses_scalar_index(store, fake_embedder):
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha"])])
    store.optimize()
    key = chunk_key(doc_id("c:/r/p/docs/a.md"), 0)
    plan = store.table.search().where(f"chunk_key = '{key}'").limit(1).explain_plan()
    assert "ScalarIndexQuery" in plan


def test_cleanup_window_must_exceed_reader_refresh(tmp_path):
    with pytest.raises(ValueError):
        Store(db_path=tmp_path / "db", embedding_dim=8, read_consistency_seconds=60, cleanup_minutes=1)


def test_drop_rebuilds_empty_table(store, fake_embedder):
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha"])])
    store.drop()
    assert store.count_rows() == 0 and store.ledger() == {}


def test_in_rejects_non_hex_ids():
    with pytest.raises(ValueError):
        Store._in(["zz"])


def test_store_defers_table_until_first_upsert(tmp_path, fake_embedder):
    s = Store(db_path=tmp_path / "lazy", embedding_dim=None)
    assert s.table is None and s.ledger() == {} and s.count_rows() == 0
    assert s.search([0.0] * 64, top_k=5, query_text="x") == []
    assert s.index_health()["rows"] == 0 and s.optimize() is True
    s.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha"])])
    assert s.table is not None and s.embedding_dim == 64 and s.count_rows() == 1
    s2 = Store(db_path=tmp_path / "lazy", embedding_dim=None)
    assert s2.embedding_dim == 64 and s2.count_rows() == 1


def test_index_health_reports_index_presence(store, fake_embedder):
    assert store.index_health()["indexes"] == []
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha"])])
    assert store.optimize() is True
    cols = sorted(tuple(i["columns"]) for i in store.index_health()["indexes"])
    assert cols == [("chunk_key",), ("text",)]


def test_optimize_is_due_only_for_what_it_can_fix(cfg, store, fake_embedder):
    cfg["index"].update(optimize_fragments=10, optimize_versions=20)

    def due(**kw):
        return optimize_due({**store.index_health(), **kw}, cfg)

    assert not due()                                                # no rows, nothing to index
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha"])])
    assert due()                                                    # rows without an index
    store.optimize()
    assert not due()
    assert due(fragments=11) and not due(fragments=10)
    assert due(expired_versions=21) and not due(expired_versions=20, versions=500)
    assert due(keyword_search={"ok": False, "error": "boom"})
    assert not due(rows=-1, indexes=[])                             # the probe failed ...
    assert due(rows=-1, indexes=[], keyword_search={"ok": False, "error": "boom"})      # ... but this is known


def test_only_versions_past_the_cleanup_window_are_expired(store, fake_embedder):
    for text in ("one", "two", "three"):
        store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", [text])])
    h = store.index_health()
    assert h["versions"] >= 3 and h["expired_versions"] == 0
    store.cleanup = timedelta(0)
    assert store.index_health()["expired_versions"] == h["versions"] - 1      # the newest IS the table


def test_the_age_of_a_version_is_elapsed_time_and_the_newest_is_the_highest(store, monkeypatch):
    """LanceDB gives naive LOCAL times. On the day the clocks go forward, 90
    minutes read as 150 on the wall, and cleanup counts the 90."""
    now = 1_800_000_000.0

    class Wall(datetime):
        """A local time whose reading is an hour ahead of what has elapsed."""
        def __new__(cls, minutes_ago):
            self = super().__new__(cls, 2027, 3, 14)
            self.minutes_ago = minutes_ago
            return self

        def timestamp(self):
            return now - self.minutes_ago * 60

    class Table:
        def list_versions(self):
            return [{"version": v, "timestamp": Wall(m)} for v, m in ((9, 600), (7, 121), (8, 90))]

        def to_lance(self):
            return self

        def get_fragments(self):
            return []

        def list_indices(self):
            return []

        def count_rows(self):
            return 1

    monkeypatch.setattr("mainframe.core.store.time.time", lambda: now)
    monkeypatch.setattr(store, "table", Table())
    store.cleanup = timedelta(hours=2)
    assert store.index_health()["expired_versions"] == 1                      # 7; not 8, and not 9, the table


class _Branch:
    """The slice of LanceDB's query builder that `Store.search` actually uses."""

    def __init__(self, df):
        self.df = df

    def limit(self, n):
        return _Branch(self.df.head(n))

    def where(self, _w, prefilter=None):
        return self

    def to_pandas(self):
        return self.df.copy()


class _SplitBranches:
    """Vector search returns ONLY `vec_df`; FTS returns ONLY `fts_df`.

    Holding the branches apart is the only way to test the merge: on a shared
    corpus the vector branch tends to find the keyword hit too, and then the
    test passes whether or not the keyword branch can contribute anything."""

    def __init__(self, real, vec_df, fts_df):
        self.real, self.vec_df, self.fts_df = real, vec_df, fts_df

    def search(self, query=None, query_type=None, **kw):
        return _Branch(self.fts_df if query_type == "fts" else self.vec_df)

    def __getattr__(self, name):
        return getattr(self.real, name)


def _split(store, fake_embedder, n_filler=6):
    """A store whose vector branch knows only filler and whose keyword branch
    knows only `rare.md`."""
    docs = [_rows(fake_embedder, f"c:/r/p/docs/f{i}.md", [f"filler {i}"]) for i in range(n_filler)]
    store.upsert_batch(docs + [_rows(fake_embedder, "c:/r/p/docs/rare.md", ["zzqx7 marker"])])
    store.optimize()
    all_rows = store.table.to_lance().to_table().to_pandas()
    needle = all_rows[all_rows["doc_path"] == "c:/r/p/docs/rare.md"]
    filler = all_rows[all_rows["doc_path"] != "c:/r/p/docs/rare.md"].copy()
    filler["_distance"] = [0.1 * (i + 1) for i in range(len(filler))]
    store.table = _SplitBranches(store.table, filler, needle)
    return store


def test_keyword_hits_never_displace_a_vector_hit(store, fake_embedder):
    """IF YOU ARE HERE BECAUSE THE KEYWORD BRANCH LOOKS DEAD: it is a backstop
    on purpose. Admitting keyword candidates was measured and lost (issue #40;
    the numbers are at the merge in `Store.search`). Changing this needs a
    frozen-index A/B (`eval/README.md`), not a reading of this code."""
    _split(store, fake_embedder)
    pool = store.search([0.0] * 64, top_k=6, query_text="zzqx7")
    assert len(pool) == 6
    assert not any(r["doc_path"] == "c:/r/p/docs/rare.md" for r in pool), \
        "a full vector pool must not be displaced by keyword hits (see issue #40)"


def test_keyword_hits_fill_the_room_the_vector_branch_leaves(store, fake_embedder):
    """The other half of the contract: a backstop is not a dead branch. When the
    vector branch is short - a small corpus, or heavy filtering - keyword hits
    are what keeps the pool full, and removing them would be a real regression."""
    _split(store, fake_embedder, n_filler=2)
    pool = store.search([0.0] * 64, top_k=6, query_text="zzqx7")
    assert any(r["doc_path"] == "c:/r/p/docs/rare.md" for r in pool), \
        "the vector branch left room; the keyword backstop must fill it"
    assert [r["doc_path"] for r in pool][:2] == ["c:/r/p/docs/f0.md", "c:/r/p/docs/f1.md"], \
        "and it fills BELOW the vector hits, never above them"


class _FtsBroken:
    """A table whose FTS queries fail the way a dangling fragment reference
    does, while every other operation works and `list_indices` keeps reporting
    the index as present - which is exactly why existence never detected it."""

    def __init__(self, real):
        self.real, self.recreated = real, 0

    def search(self, *a, **kw):
        if kw.get("query_type") == "fts":
            raise RuntimeError("the input to a take operation specified fragment id 89 "
                               "but this fragment does not exist in the dataset")
        return self.real.search(*a, **kw)

    def create_fts_index(self, *a, **kw):
        self.recreated += 1
        return self.real.create_fts_index(*a, **kw)

    def __getattr__(self, name):
        return getattr(self.real, name)


def test_a_failing_keyword_branch_is_reported_not_swallowed(store, fake_embedder, caplog):
    """A caught FTS error meant the query was answered vector-only with nothing
    saying so - a degraded hybrid search is externally indistinguishable from a
    healthy one. It is recorded where status and optimize can both see it, and
    warned ONCE rather than per query."""
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha beta"])])
    store.optimize()
    assert store.index_health()["keyword_search"] == {"ok": True, "error": None}

    store.table = _FtsBroken(store.table)
    q = fake_embedder.embed_query("alpha")
    with caplog.at_level(logging.WARNING):
        store.search(q, top_k=5, query_text="alpha")          # still answers
        store.search(q, top_k=5, query_text="alpha")          # and again
    warnings = [r for r in caplog.records if "keyword search is failing" in r.message]
    assert len(warnings) == 1, "one warning per outage, not one per query"

    health = store.index_health()["keyword_search"]
    assert health["ok"] is False and "fragment id 89" in health["error"]


def test_optimize_repairs_a_keyword_index_that_exists_but_does_not_answer(store, fake_embedder):
    """`_has_index("text")` reports the index as present while every real query
    fails, so the create-if-missing check left it broken forever and optimize
    returned ok beside it. The trigger is an observed failure, because a
    synthetic probe passes on precisely this index."""
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha beta"])])
    store.optimize()
    broken = _FtsBroken(store.table)
    store.table = broken
    store.search(fake_embedder.embed_query("alpha"), top_k=5, query_text="alpha")
    assert store.fts_error is not None and broken.recreated == 0

    assert store.optimize() is True
    assert broken.recreated == 1, "the index existed, so only an observed failure could trigger this"
    assert store.index_health()["keyword_search"] == {"ok": True, "error": None}


def test_creating_a_missing_index_also_clears_the_failure_that_reported_it(store, fake_embedder):
    """Missing and broken both mean "these postings are not usable", so they take
    ONE build path. A create branch that forgot to clear the flag would report a
    healthy index as broken, then rebuild every posting on the next optimize to
    fix a flag - the waste the healthy-index test exists to forbid."""
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha beta"])])
    # a search BEFORE the first optimize: there is no FTS index yet, so the
    # keyword branch fails and records it while the index is genuinely absent.
    store.search(fake_embedder.embed_query("alpha"), top_k=5, query_text="alpha")
    assert store.fts_error is not None

    assert store.optimize() is True
    assert store.index_health()["keyword_search"] == {"ok": True, "error": None}

    counting = _FtsBroken(store.table)
    counting.search = counting.real.search          # healthy now
    store.table = counting
    assert store.optimize() is True
    assert counting.recreated == 0, "a cleared flag must not leave a rebuild queued"


def test_a_healthy_keyword_index_is_never_recreated(store, fake_embedder):
    """Recreating an FTS index on every optimize would rebuild the postings of
    the whole table on a 15-minute timer."""
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha beta"])])
    store.optimize()
    counting = _FtsBroken(store.table)
    counting.search = counting.real.search          # healthy: FTS works
    store.table = counting
    assert store.optimize() is True
    assert counting.recreated == 0 and store.fts_error is None


def _fts(store, term):
    return store.table.search(term, query_type="fts").limit(10).to_pandas()


def test_optimize_never_hands_lance_an_index_over_a_vanished_fragment(store, fake_embedder):
    """Issue #49 (mechanism: `Store._vanished_indexed_fragments`). Nothing here
    is compacted - ordinary upserts and optimizes are the whole trigger, as in
    production."""
    a = "c:/r/p/docs/a.md"
    store.upsert_batch([_rows(fake_embedder, a, ["alpha one", "alpha two"])])
    assert store.optimize()                                             # FTS covers {0}
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/b.md", ["beta one"])])
    assert store.optimize()                                             # merge: FTS covers {0, 1}
    store.upsert_batch([_rows(fake_embedder, a, ["alpha one edited", "alpha two edited"], file_hash="fh2")])
    live = {f.fragment_id for f in store.table.to_lance().get_fragments()}
    assert 0 not in live, "editing every row of fragment 0 makes lance drop the fragment"
    assert store._vanished_indexed_fragments() == {0}, "the index still covers it"
    assert len(_fts(store, "alpha")) == 2, "a covered-but-missing fragment is masked, not broken"

    assert store.optimize()                                             # the merge that used to dangle it
    assert sorted(_fts(store, "alpha")["text"]) == ["alpha one edited", "alpha two edited"]
    assert store.search(fake_embedder.embed_query("alpha"), top_k=5, query_text="alpha")
    assert store.index_health()["keyword_search"] == {"ok": True, "error": None}


def test_search_snapshots_the_table_against_a_concurrent_drop(store, fake_embedder):
    """`search` runs on to_thread workers while `rebuild` -> `drop()` nulls
    `self.table` on the writer thread. Re-reading the attribute inside the
    retry meant `self.table.checkout_latest()` hit None and raised an
    UNCAUGHT AttributeError — a bare 500. One snapshot at the top fixes it."""
    store.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["qwen reranker hybrid search"])])
    store.optimize()

    class DroppingTable:
        """Fails the first read and nulls store.table, as drop() would."""
        def __init__(self, real):
            self.real, self.calls = real, 0

        def search(self, *a, **kw):
            self.calls += 1
            if self.calls == 1:
                store.table = None
                raise RuntimeError("dataset version was removed")
            return self.real.search(*a, **kw)

        def __getattr__(self, name):
            return getattr(self.real, name)

    store.table = DroppingTable(store.table)
    q = fake_embedder.embed_query("qwen reranker")
    res = store.search(q, top_k=5, query_text="qwen reranker")      # must not raise
    assert [r["doc_path"] for r in res] == ["c:/r/p/docs/a.md"]
    store.table = None
    assert store.search(q, top_k=5, query_text="qwen reranker") == []


def test_dim_mismatch_on_reopen_is_typed(tmp_path, fake_embedder):
    s1 = Store(db_path=tmp_path / "dimdb", embedding_dim=64)
    s1.upsert_batch([_rows(fake_embedder, "c:/r/p/docs/a.md", ["alpha"])])
    s2 = Store(db_path=tmp_path / "dimdb", embedding_dim=8)
    assert s2.embedding_dim == 64
    bad = _rows(fake_embedder, "c:/r/p/docs/b.md", ["beta"])
    for row in bad.rows:
        row["vector"] = [0.0] * 8
    with pytest.raises(ValueError, match="embedding dim"):
        s2.upsert_batch([bad])
