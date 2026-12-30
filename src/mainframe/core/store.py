"""LanceDB store — a derived, rebuildable cache of chunk rows.

- One `merge_insert` per batch on the deterministic `chunk_key`; the
  not-matched-by-source delete is scoped to the batch's documents by hex
  `doc_id`, so a shrinking document loses only its stale keys and every
  other document is untouched.
- The index is self-describing: `ledger()` derives {doc_path: file_hash}
  from a projected scan. There is no manifest.
- Readers refresh via `read_consistency_interval`; the cleanup window is
  asserted far larger than that interval so a reader is never pinned to a
  version that compaction deletes.
- A fingerprint answers "what produced these rows?": the FINGERPRINT of the
  settings they were built under, so a changed chunk size or embedder is
  detected instead of silently mixing two regimes into one index. Native
  encoding also persists that identity in the table schema.
- There is no ownership protocol, because there is no collision to arbitrate:
  v2 keeps its rows in `<mainframe_dir>/index.lancedb`, a namespace of its own.
  The retired v1 stdio server kept `.lancedb` in the same directory with an
  incompatible `chunks` table, and that directory may still exist on disk; it
  is never opened. Two namespaces were simpler than teaching two shipping
  implementations not to destroy each other's table.
"""

import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import lancedb
import pyarrow as pa

from mainframe.core.chunker import CHUNKER_REVISION
from mainframe.core.classify import CAPTURE_LANE, PUBLISHED_KINDS
from mainframe.memory.atomic import write_atomic

logger = logging.getLogger(__name__)

TABLE = "chunks"
_HEX32 = re.compile(r"[0-9a-f]{32}")

# How far below the worst vector hit a keyword-only candidate starts. The tier
# boost is applied afterwards, so the value matters: one well-boosted tier can
# still pass the last hits of another (`Store.search` says why it may).
_BACKSTOP = 1.01

# Default search: all knowledge, plus captures an author published by kind.
_PUBLISHED_SQL = ", ".join(f"'{k}'" for k in sorted(PUBLISHED_KINDS))
DEFAULT_WHERE = f"lane != '{CAPTURE_LANE}' OR source_type IN ({_PUBLISHED_SQL})"

# v2's index directory under `mainframe_dir`. Named here, read by everything
# that opens the live index (the daemon, the eval harness) so the namespace is
# one value rather than a string repeated per call site.
INDEX_DIRNAME = "index.lancedb"
FORMAT_VERSION = 1

# The fingerprint fields whose change makes the STORED VECTORS incomparable
# to a freshly embedded query, rather than merely making the index
# heterogeneous. See `IndexStaleError` for why that asymmetry exists.
EMBEDDER_FIELD = "embedder_model"
ENCODING_FIELD = "embedding_contract"
_NATIVE_FINGERPRINT = b'mainframe.native_fingerprint'


class IndexStaleError(RuntimeError):
    """These rows were built under settings that are no longer in force.

    Drift used to be computed, reported in `status`, and then permitted — so
    one table could hold rows chunked under two different rules, or vectors
    from two same-dimension embedders, while the marker claimed otherwise.
    Visibility is not a guarantee: the index is STALE, and the only honest
    repair is an offline rebuild.

    The refusal is deliberately ASYMMETRIC. Every WRITE is refused under any
    drift, because a write is what mixes the regimes. A READ is refused only
    when the EMBEDDER or its ENCODING CONTRACT changed, because then the
    stored vectors no longer live in the same space as the query's; a chunk
    size or frontmatter change leaves every row still meaningful, merely
    inconsistent with what a rebuild would produce, and refusing to answer
    would be worse than answering from a heterogeneous index."""


@dataclass
class BatchResult:
    upserted_rows: int
    deleted_docs: int


def optimize_due(health: dict, config: dict) -> bool:
    """Is an optimize worth what it writes? `health` is `Store.index_health()`.

    An optimize rewrites the table whatever changed: about half a gigabyte for a
    five-row edit at 93,000 rows. Waiting costs no answer, because vector search
    is exact and keyword search also scans the rows its index does not hold yet.
    So one is due only when

    - an index is missing or a keyword query has failed: `optimize` repairs both;
    - every search visits more than `optimize_fragments` fragments;
    - more than `optimize_versions` versions have outlived the cleanup window. A
      younger version survives any optimize, so counting it would ask for one
      after another."""
    if not health["keyword_search"]["ok"]:
        return True
    if health["rows"] < 0:
        return False                    # the probe failed: nothing else is known
    indexed = {column for i in health["indexes"] for column in i["columns"]}
    return ((health["rows"] > 0 and not {"text", "chunk_key"} <= indexed)
            or health["fragments"] > int(config["index"].get("optimize_fragments", 10))
            or health["expired_versions"] > int(config["index"].get("optimize_versions", 20)))


class Store:
    def __init__(self, db_path, embedding_dim: int | None = None, tier_boost: dict | None = None,
                 recency_weight: float = 0.0, recency_halflife_days: float = 90.0,
                 read_consistency_seconds: int = 30, cleanup_minutes: int = 120,
                 fingerprint: dict | None = None):
        self.tier_boost = tier_boost or {}
        self._recency_weight = recency_weight
        self._recency_halflife = (recency_halflife_days
                                  if recency_halflife_days and recency_halflife_days > 0 else 90.0)
        self.db_path = Path(db_path)
        self.embedding_dim = embedding_dim
        self.fingerprint = fingerprint
        self.config_drift: dict = {}
        # The last observed keyword-search failure, or None. Written by `search`
        # (readers) and cleared by `_ensure_indexes` (the writer thread): one
        # small assignment either way, never read-modify-write, so the honest
        # weak guarantee - a reader may observe a repair a moment late - costs
        # nothing and needs no lock on the search path.
        self.fts_error: str | None = None
        self.cleanup = timedelta(minutes=cleanup_minutes)
        refresh = timedelta(seconds=read_consistency_seconds)
        if self.cleanup < refresh * 20:
            raise ValueError(
                f"cleanup_minutes ({cleanup_minutes}) must be far larger than "
                f"read_consistency_seconds ({read_consistency_seconds}) or a reader can be pinned "
                "to a version that compaction deletes")
        self.db = lancedb.connect(str(db_path), read_consistency_interval=refresh)
        self.table = None
        self._ensure_table()

    @staticmethod
    def search_kwargs_from_config(config: dict) -> dict:
        return {
            "tier_boost": config.get("tiers", {}),
            "recency_weight": config["search"].get("recency_weight", 0.0),
            "recency_halflife_days": config["search"].get("recency_halflife_days", 90),
            "read_consistency_seconds": config["index"].get("read_consistency_seconds", 30),
            "cleanup_minutes": config["index"].get("cleanup_minutes", 120),
        }

    @staticmethod
    def fingerprint_from_config(config: dict) -> dict:
        """The settings that decide what a row LOOKS like. Changing any of them
        leaves every existing row untouched while new documents enter a
        different regime, and nothing about the row itself records which regime
        produced it — so the index records them once, in the marker, and
        reports a difference as drift."""
        chunker = config.get("chunker", {})
        fingerprint = {
            "embedder_model": config.get("embedder", {}).get("model", ""),
            "chunk_size": int(chunker.get("chunk_size", 256)),
            "overlap_ratio": float(chunker.get("overlap_ratio", 0.35)),
            "strip_frontmatter": bool(chunker.get("strip_frontmatter", False)),
            "contextual": bool(config.get("contextual", {}).get("enabled", False)),
        }
        # drop_headings decides which ROWS exist at all, so it belongs in the
        # fingerprint too. Stored sorted: the filter's meaning is set-like, so
        # reordering a user's patterns is not a real change. Included only
        # when non-empty so an empty list (today's default) fingerprints
        # IDENTICALLY to a config from before this key existed — upgrading
        # must never force a rebuild on its own.
        drop_headings = sorted(chunker.get("drop_headings") or [])
        if drop_headings:
            fingerprint["drop_headings"] = drop_headings
        from mainframe.core.encoding import native_contract
        contract = native_contract(config)
        if contract:
            fingerprint[ENCODING_FIELD] = contract
        return fingerprint

    # ---------- schema ----------

    def _schema(self) -> pa.Schema:
        schema = pa.schema([
            pa.field("chunk_key", pa.string()),
            pa.field("doc_id", pa.string()),
            pa.field("doc_path", pa.string()),
            pa.field("project", pa.string()),
            pa.field("lane", pa.string()),
            pa.field("source_type", pa.string()),
            pa.field("file_hash", pa.string()),
            pa.field("content_hash", pa.string()),
            pa.field("text", pa.string()),
            pa.field("heading", pa.string()),
            pa.field("chunk_index", pa.int32()),
            pa.field("char_start", pa.int32()),
            pa.field("char_end", pa.int32()),
            pa.field("token_count", pa.int32()),
            pa.field("vector", pa.list_(pa.float32(), self.embedding_dim)),
            pa.field("authored_at", pa.string()),
            pa.field("indexed_at", pa.string()),
        ])
        if (self.fingerprint or {}).get(ENCODING_FIELD):
            # Native identity belongs to the table that owns the vectors. Its
            # loss must not turn a sidecar rewrite into silent compatibility.
            schema = schema.with_metadata({_NATIVE_FINGERPRINT: json.dumps(self.fingerprint).encode('utf-8')})
        return schema

    def _table_names(self):
        resp = self.db.list_tables()
        return list(getattr(resp, "tables", resp))

    # ---------- fingerprint marker ----------

    def _marker_path(self) -> Path:
        """Sibling of the database directory, never inside it: LanceDB owns
        everything under `.lancedb` and is free to prune what it does not
        recognize."""
        return self.db_path.with_name(self.db_path.name + ".meta.json")

    def _stored_fingerprint(self) -> dict:
        """The settings that built these rows, {} when nothing recorded them. A
        native index carries them in its own schema, any other in the marker."""
        embedded = (self.table.schema.metadata or {}).get(_NATIVE_FINGERPRINT)
        if embedded is None:
            return self._marker_file().get("fingerprint") or {}
        try:
            fingerprint = json.loads(embedded)
            if not isinstance(fingerprint, dict) or not isinstance(fingerprint.get(ENCODING_FIELD), dict):
                raise ValueError('native identity is incomplete')
        except (ValueError, TypeError):
            return {ENCODING_FIELD: 'unreadable native identity'}
        return fingerprint

    def _marker_file(self) -> dict:
        """The marker file as written, {} when absent, damaged, or not an object."""
        try:
            data = json.loads(self._marker_path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            # A damaged marker records nothing about the rows, so it is treated
            # as absent: the current settings become the baseline again. It
            # cannot be evidence of anything else — nobody else writes here.
            logger.warning(f"index marker unreadable ({e}); treated as absent")
            return {}
        return data if isinstance(data, dict) else {}

    def chunker_revision(self) -> int:
        """The `CHUNKER_REVISION` this index's rows were last reconciled to; an
        absent or unreadable value is revision 1, everything before the field
        existed. Not part of the fingerprint: upgrading the chunker must never
        read as drift or force a rebuild (see `fingerprint_from_config`), so the
        pipeline repairs the affected files in place and records the revision."""
        value = self._marker_file().get("chunker_revision")
        return value if isinstance(value, int) and value > 0 else 1

    def record_chunker_revision(self, revision: int):
        """Rewrite the marker with the revision, keeping every other field as
        stored: the fingerprint here describes what BUILT the rows, so replacing
        it with today's would launder drift."""
        data = self._marker_file() or {"format_version": FORMAT_VERSION, "fingerprint": self.fingerprint or {}}
        data["chunker_revision"] = revision
        write_atomic(self._marker_path(), json.dumps(data, indent=2) + "\n")

    def _write_marker(self, chunker_revision: int | None = None):
        data = {"format_version": FORMAT_VERSION, "fingerprint": self.fingerprint or {}}
        stored = chunker_revision if chunker_revision is not None else self._marker_file().get("chunker_revision")
        if stored is not None:
            data["chunker_revision"] = stored       # a fingerprint rewrite is not a re-chunk
        write_atomic(self._marker_path(), json.dumps(data, indent=2) + "\n")

    def _note_drift(self):
        stored = self._stored_fingerprint()
        if self.fingerprint is None:
            if ENCODING_FIELD in stored:
                self.config_drift = {ENCODING_FIELD: [stored[ENCODING_FIELD], None]}
            return                          # this caller did not ask (eval harness, offline tools)
        if not stored:
            if ENCODING_FIELD in self.fingerprint:
                self.config_drift = {ENCODING_FIELD: [None, self.fingerprint[ENCODING_FIELD]]}
                return
            # Nothing was ever recorded for these rows (an index built before
            # the marker existed, or a damaged one): an unrecorded past cannot
            # be reported as drift, so the current settings become the baseline.
            self._write_marker()
            return
        fields = set(self.fingerprint)
        if ENCODING_FIELD in stored:
            fields.add(ENCODING_FIELD)  # A native -> legacy change must also refuse reads.
        self.config_drift = {k: [stored.get(k), self.fingerprint.get(k)] for k in fields
                             if stored.get(k) != self.fingerprint.get(k)}
        for field, (was, now) in self.config_drift.items():
            # The marker keeps the OLD values until a rebuild actually
            # re-creates the rows: it describes what produced them, not what
            # the config says today.
            logger.warning("index config drift: %s was %r when this index was built, is %r now — "
                           "the index is stale until `mainframe rebuild`", field, was, now)

    def refuse_if_stale(self, operation: str):
        """Raise unless this index was built under the settings now in force.

        One predicate (`config_drift`), one raiser, two call sites. The mutation
        itself calls it, because that is where the invariant lives; the pipeline
        calls it FIRST, before it embeds anything, because a refusal that
        arrives after a GPU pass costs that pass every debounce window."""
        if not self.config_drift:
            return
        detail = "; ".join(f"{k}: {was!r} -> {now!r}" for k, (was, now) in sorted(self.config_drift.items()))
        raise IndexStaleError(
            f"{operation} refused: this index was built under different settings ({detail}). "
            "Stop the daemon and run `mainframe rebuild`, or restore the previous settings.")

    def _create_table(self, dim: int):
        self.embedding_dim = dim
        self.table = self.db.create_table(TABLE, schema=self._schema())
        self.config_drift = {}
        # A new table holds only rows the current chunker will produce, so the
        # first rescan has nothing to re-chunk.
        self._write_marker(chunker_revision=CHUNKER_REVISION)
        logger.info(f"Created chunks table (dim={dim})")

    def _ensure_table(self):
        if TABLE in self._table_names():
            self.table = self.db.open_table(TABLE)
            on_disk = self.table.schema.field("vector").type.list_size
            if self.embedding_dim is not None and self.embedding_dim != on_disk:
                logger.warning("index vector dim %d != configured %d — run a rebuild",
                                on_disk, self.embedding_dim)
            self.embedding_dim = on_disk    # the index is truth
            self._note_drift()
        elif self.embedding_dim is not None:
            self._create_table(self.embedding_dim)
        else:
            self.table = None   # deferred to the first upsert (the daemon learns dim from the embedder)

    def _has_index(self, column: str) -> bool:
        try:
            return any(list(getattr(i, "columns", [])) == [column] for i in self.table.list_indices())
        except Exception:
            return False

    def _vanished_indexed_fragments(self) -> set:
        """Fragment ids the FTS index still covers but the dataset no longer has.

        Re-indexing every document in a fragment deletes all of its rows, and
        lance then drops the fragment itself. The postings naming its rows are
        HARMLESS while the fragment stays in the index's bitmap: the query
        prefilter masks every row of a covered-but-missing fragment. What breaks
        them is the index MERGE inside `table.optimize()`, which recomputes the
        bitmap from the fragments that exist while copying every old posting
        as-is (lance 3.0.0 `index/append.rs` intersects the bitmap, and the
        inverted index ignores the `valid_old_fragments` it is handed). From
        then on nothing masks those rows, and any query whose matches include
        one fails with "fragment id N does not exist" (issue #49)."""
        ds = self.table.to_lance()
        live = {f.fragment_id for f in ds.get_fragments()}
        covered = set()
        for index in ds.describe_indices():
            if list(index.field_names) == ["text"]:
                for segment in index.segments:
                    covered |= set(segment.fragment_ids)
        return covered - live

    def _fts_rebuild_reason(self) -> str | None:
        """Why the FTS postings must be rebuilt from the live rows now, or None.

        Three reasons, ONE build path (`_ensure_indexes`), so the clearing of
        `fts_error` cannot be forgotten on one of them. The first is an OBSERVED
        failure, not a probe: a synthetic query only fails if it happens to
        match rows in a missing fragment, so a probe reports health it has not
        established, and `search` records what the real workload sees. The
        third is the state that the next merge would turn into the first."""
        if self.fts_error is not None:
            return f"a query failed: {self.fts_error}"
        if not self._has_index("text"):
            return "no index yet"
        vanished = self._vanished_indexed_fragments()
        if vanished:
            return f"it covers fragments the dataset no longer has: {sorted(vanished)}"
        return None

    def _ensure_indexes(self) -> bool:
        """FTS on text + BTREE on chunk_key, created lazily once rows exist
        (an empty table cannot be indexed). Idempotent.

        An index that EXISTS is not an index that ANSWERS: `_has_index("text")`
        reports a dangling index as present, so this method used to leave it
        broken forever and `optimize` returned ok beside it. Recreating it
        rebuilds the postings from the current dataset, which is what actually
        clears a dangling reference - and, done BEFORE lance merges the index,
        what prevents one (`_vanished_indexed_fragments`).
        """
        if self.table is None:
            return True
        try:
            if self.table.count_rows() == 0:
                return True
            reason = self._fts_rebuild_reason()
            if reason:
                self.table.create_fts_index("text", replace=True)
                logger.info(f"Built FTS index on text ({reason})")
                self.fts_error = None
            if not self._has_index("chunk_key"):
                self.table.create_scalar_index("chunk_key", index_type="BTREE")
                logger.info("Created BTREE index on chunk_key")
            return True
        except Exception as e:
            logger.warning(f"index check/create failed (non-fatal): {e}")
            return False

    # ---------- writes ----------

    @staticmethod
    def _in(ids) -> str:
        ids = list(ids)
        for i in ids:
            if not _HEX32.fullmatch(i):
                raise ValueError(f"not a 32-hex doc_id: {i!r}")
        return "doc_id IN (" + ", ".join(f"'{i}'" for i in ids) + ")"

    def upsert_batch(self, docs: list, deleted_doc_ids=()) -> BatchResult:
        """ONE merge for the batch. `docs` must contain only documents whose
        every stage succeeded (the caller leaves failed files out, so their
        previous rows survive). A DocRows with no rows means "this document is
        now empty": its old rows are deleted. A doc_id that appears in both
        `docs` and `deleted_doc_ids` was just upserted, so the stale delete
        request for it is dropped — the upsert wins."""
        self.refuse_if_stale("indexing")
        rows = [r for d in docs for r in d.rows]
        if self.table is None:
            if not rows:
                return BatchResult(0, 0)
            self._create_table(len(rows[0]["vector"]))
        if rows and len(rows[0]["vector"]) != self.embedding_dim:
            raise ValueError(
                f"embedding dim {len(rows[0]['vector'])} != index dim {self.embedding_dim}; "
                "run `mainframe rebuild`")
        ids = [d.doc_id for d in docs]
        if rows:
            (self.table.merge_insert("chunk_key")
                 .when_matched_update_all()
                 .when_not_matched_insert_all()
                 .when_not_matched_by_source_delete(self._in(ids))
                 .execute(pa.Table.from_pylist(rows, schema=self.table.schema)))
        elif ids:
            self.table.delete(self._in(ids))
        deleted = set(deleted_doc_ids) - {d.doc_id for d in docs}
        if deleted:
            self.table.delete(self._in(deleted))
        logger.info(f"upsert_batch: {len(rows)} rows across {len(docs)} docs, "
                    f"{len(deleted)} docs deleted")
        return BatchResult(len(rows), len(deleted))

    def optimize(self) -> bool:
        """Ensure the FTS/BTREE indexes answer, THEN compact and clean up
        versions older than the cleanup window. Returns True only when both
        steps succeeded (or there is no table yet).

        The order is load-bearing: `table.optimize()` also merges new rows into
        the existing indexes, and that merge is what turns an index over a
        vanished fragment from masked into dangling
        (`_vanished_indexed_fragments`). An index already dangling - or one
        dangled because the check above failed - no longer shows a vanished
        fragment, so the observed-failure trigger (`fts_error`) repairs it."""
        if self.table is None:
            return True
        idx = self._ensure_indexes()
        ok = True
        try:
            self.table.optimize(cleanup_older_than=self.cleanup)
        except Exception as e:
            logger.warning(f"optimize failed (non-fatal): {e}")
            ok = False
        return ok and idx

    def drop(self):
        """A rebuild is the ONE moment the fingerprint may move: every row is
        about to be produced again under the current settings, so the marker is
        rewritten here and the drift cleared — otherwise the very next
        `upsert_batch` would refuse the rebuild it is performing.

        The table is NOT re-created. Re-creating it pinned the OLD vector
        dimension, which is the one drift a rebuild most obviously has to
        survive: production opens with `embedding_dim=None` and learns the dim
        from disk, so swapping to a differently-sized embedder emptied the
        index and then died on the first batch with `embedding dim 128 !=
        index dim 64` — telling the operator to run the rebuild they were
        already running. Forgetting the dim too lets the first batch create the
        table at the dimension the new embedder actually produces."""
        if TABLE in self._table_names():
            self.db.drop_table(TABLE)
        self.table = None
        self.embedding_dim = None
        self.config_drift = {}
        self._write_marker()

    # ---------- reads ----------
    #
    # Readers SHARE the writer's `self.table` handle across threads (search runs
    # on asyncio.to_thread workers while merge/optimize run on the mutation
    # thread), so every read method snapshots the attribute ONCE into a local
    # and uses that: cheap hygiene against a handle that could be replaced
    # mid-call and raise an uncaught AttributeError.

    def _scan(self, columns: list, table=None):
        """Projected read (never the vector column unless asked)."""
        tbl = self.table if table is None else table
        return tbl.to_lance().to_table(columns=columns).to_pandas()

    def count_rows(self) -> int:
        tbl = self.table
        if tbl is None:
            return 0
        return tbl.count_rows()

    def ledger(self) -> dict:
        """{doc_path: file_hash} for every indexed document.

        RAISES on a failed scan. `{}` is a real answer — "this index holds
        nothing" — and a caller that cannot tell it from "I could not look"
        prunes against a ledger it never read. Only the no-table and empty-table
        cases return it."""
        tbl = self.table
        if tbl is None:
            return {}
        try:
            if tbl.count_rows() == 0:
                return {}
            df = self._scan(["doc_path", "file_hash"], table=tbl)
            return dict(zip(df["doc_path"], df["file_hash"]))
        except Exception as e:
            logger.warning(f"ledger scan failed: {e}")
            raise

    def session_capture_paths(self) -> list:
        """doc_paths of capture rows classified `session`: the candidates a
        rescan re-reads for a published kind. RAISES on a failed scan, like
        `ledger`."""
        tbl = self.table
        if tbl is None:
            return []
        rows = tbl.to_lance().to_table(columns=["doc_path"],
                                       filter=f"lane = '{CAPTURE_LANE}' AND source_type = 'session'")
        return sorted(set(rows.column("doc_path").to_pylist()))

    def chunk_layouts(self) -> dict:
        """{doc_path: [(chunk_index, heading, char_start, char_end), ...]} in chunk
        order, from ONE projected scan: what a rescan compares a fresh chunking
        against. RAISES on a failed scan, like `ledger`."""
        tbl = self.table
        if tbl is None:
            return {}
        cols = ["doc_path", "chunk_index", "heading", "char_start", "char_end"]
        rows = tbl.to_lance().to_table(columns=cols).to_pydict()
        layouts: dict = {}
        for path, *layout in zip(*(rows[c] for c in cols)):
            layouts.setdefault(path, []).append(tuple(layout))
        return {path: sorted(chunks) for path, chunks in layouts.items()}

    def search(self, query_embedding, top_k: int = 20, include_captures: bool = False,
               query_text: str = "") -> list:
        """Vector candidates with a keyword backstop, tier-boosted, stably ordered."""
        import pandas as pd

        if {EMBEDDER_FIELD, ENCODING_FIELD}.intersection(self.config_drift):
            self.refuse_if_stale("search")
        tbl = self.table
        if tbl is None:
            return []

        where = None if include_captures else DEFAULT_WHERE

        # Both branches PREFILTER: the predicate runs before the top_k cut, so
        # excluded rows cannot fill the pool's slots (#76 was the keyword branch
        # taking its top_k first and the post-filter below emptying it). The
        # vector builder keeps an implicit mode unless told; the keyword one
        # defaults to prefilter, passed anyway so neither depends on a default.
        def _vec():
            q = tbl.search(query_embedding).limit(top_k)
            if where:
                q = q.where(where, prefilter=True)
            return q.to_pandas()

        def _fts():
            q = tbl.search(query_text, query_type="fts")
            if where:
                q = q.where(where, prefilter=True)
            return q.limit(top_k).to_pandas()

        try:
            vec = _vec()
        except Exception as e:
            logger.warning(f"vector search failed ({e}); checkout_latest and retry")
            tbl.checkout_latest()
            vec = _vec()

        fts = pd.DataFrame()
        if query_text:
            try:
                fts = _fts()
            except Exception as e:
                logger.debug(f"FTS search failed ({e}); checkout_latest and retry")
                try:
                    tbl.checkout_latest()
                    fts = _fts()
                except Exception as e2:
                    # A caught FTS error is a DEGRADED ANSWER, not a debug
                    # detail: this query is about to be answered vector-only and
                    # nothing in the response says so. Warn once per outage -
                    # per query would be one line per search, forever - and
                    # leave the reason where `optimize` and `status` can see it.
                    if self.fts_error is None:
                        logger.warning("keyword search is failing; answering vector-only. The next "
                                       "optimize rebuilds the index, or run `mainframe optimize` "
                                       f"to do it now: {e2}")
                    self.fts_error = str(e2)

        # THE POOL IS VECTOR-SELECTED AND KEYWORD-BACKSTOPPED, BY MEASUREMENT.
        #
        # A keyword-only hit starts below EVERY vector hit, so within one tier it
        # fills only the room the vector branch leaves. The tier boost comes
        # after that, so a hit from a preferred tier can take one of the last
        # places from a tier below it; with the shipped tiers most full pools
        # hold a few. Ranking them strictly last was measured on the same 49
        # queries and lost 0.023 composite, so the order stands. `search` is
        # semantic with a keyword backstop, not a hybrid merge. The two tests
        # named `test_keyword_hits_*` pin that for one tier.
        #
        # Admitting keyword-only candidates was measured on a frozen index
        # (issue #40: 49 queries, one corpus for every arm, baseline reproduced
        # to the last digit). Admitting all of them cost 0.019 composite;
        # reserving three of twenty slots cost 0.015. They rescue an occasional
        # answer, but BM25 matches on rare tokens are lexical decoys that the
        # cross-encoder ranks above the right passage more often. Revisit only
        # with queries written for identifiers that ONLY keyword search can
        # find - this set was authored against a vector-only pool and cannot
        # contain one.
        if not fts.empty and not vec.empty:
            new = fts[~fts["chunk_key"].isin(set(vec["chunk_key"]))]
            if not new.empty:
                new = new.copy()
                new["_distance"] = float(vec["_distance"].max()) * _BACKSTOP
                vec = pd.concat([vec, new], ignore_index=True)
        elif vec.empty and not fts.empty:
            # Nothing from the vector branch: the backstop IS the pool.
            vec = fts.copy()
            vec["_distance"] = 1.0
        if vec.empty:
            return []
        if where and "lane" in vec.columns:
            vec = vec[(vec["lane"] != CAPTURE_LANE) | vec["source_type"].isin(PUBLISHED_KINDS)]
            if vec.empty:
                return []

        boost = vec["source_type"].map(self.tier_boost).fillna(1.0)
        vec = vec.copy()
        vec["boosted_score"] = vec["_distance"] * boost
        if self._recency_weight > 0 and "authored_at" in vec.columns:
            ts = pd.to_datetime(vec["authored_at"], errors="coerce")
            now = pd.Timestamp.now(tz=ts.dt.tz) if getattr(ts.dtype, "tz", None) else pd.Timestamp.now()
            ages = (now - ts).dt.total_seconds() / 86400.0
            factors = 1.0 - self._recency_weight * (0.5 ** (ages.clip(lower=0) / self._recency_halflife))
            vec["boosted_score"] *= factors.fillna(1.0)
        vec = vec.sort_values(["boosted_score", "doc_path", "chunk_index"], kind="mergesort").head(top_k)
        vec = vec.drop(columns=["vector"], errors="ignore")
        return vec.to_dict("records")

    @property
    def keyword_search(self) -> dict:
        """Whether the keyword backstop is answering.

        `ok` is OBSERVATIONAL: it means no FTS query has failed since the last
        repair, not that one has been verified to work. Verification is not
        available - a synthetic probe passes on an index whose real queries
        fail, because it only breaks if it happens to match the missing rows.
        Claiming health from such a probe is the defect this reports, not a fix
        for it, so the weaker true statement is the one published.
        """
        return {"ok": self.fts_error is None, "error": self.fts_error}

    def index_health(self) -> dict:
        tbl = self.table
        if tbl is None:
            return {"fragments": 0, "versions": 0, "expired_versions": 0, "rows": 0, "indexes": [],
                    "keyword_search": self.keyword_search}
        try:
            ds = tbl.to_lance()
            indexes = [{"columns": list(getattr(i, "columns", [])), "type": str(getattr(i, "index_type", ""))}
                       for i in tbl.list_indices()]
            versions = sorted(tbl.list_versions(), key=lambda v: v["version"])
            # Elapsed time, as cleanup counts it. The timestamps are naive LOCAL
            # ones: compared as such, an hour comes or goes with the clocks.
            cutoff = time.time() - self.cleanup.total_seconds()
            return {"fragments": len(ds.get_fragments()), "versions": len(versions),
                    # Not the newest: it is the table, however old it is.
                    "expired_versions": sum(v["timestamp"].timestamp() < cutoff for v in versions[:-1]),
                    "rows": ds.count_rows(), "indexes": indexes,
                    "keyword_search": self.keyword_search}
        except Exception as e:
            logger.warning(f"index_health failed: {e}")
            return {"fragments": -1, "versions": -1, "expired_versions": -1, "rows": -1, "indexes": [],
                    "keyword_search": self.keyword_search}
