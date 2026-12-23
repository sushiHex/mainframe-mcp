"""Shared test helpers for the v2 package's GPU-free suite."""

import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# MCPServer's transport security rejects a portless Host header, and httpx
# normalizes away a default-port URL's port (a portless base_url is answered
# 421), so a TestClient's base_url carries an explicit, fictitious port.
BASE = "http://127.0.0.1:8420"
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def write_md(path: Path, text: str) -> Path:
    """Write a markdown file with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def searchable_doc(cfg) -> Path:
    """The one document the daemon-level tests index and then search for."""
    return write_md(Path(cfg["paths"]["repos_dir"]) / "p" / "docs" / "a.md", "# T\n\nqwen3 reranker text.\n")


def rpc(client, path, method, params=None, id=1):
    r = client.post(path, content=json.dumps({"jsonrpc": "2.0", "id": id, "method": method, "params": params or {}}),
                    headers=HEADERS)
    assert r.status_code == 200, r.text
    return r.json()


def call(client, path, name, **arguments):
    """A tool call's reply, parsed."""
    res = rpc(client, path, "tools/call", {"name": name, "arguments": arguments})["result"]
    return json.loads(res["content"][0]["text"])


def rec(**fields) -> str:
    """One transcript record: compact, as Claude Code writes it."""
    return json.dumps(fields, separators=(",", ":"))


def read_jsonl(path: Path) -> list:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def ledger(distill: Path) -> list:
    return read_jsonl(distill / "attempts.jsonl")


def accounted(distill: Path) -> tuple[dict, set, set]:
    """(the budget, the reservations it counted on its day, those the ledger records for that day)."""
    b = json.loads((distill / "budget.json").read_text("utf-8"))
    want = {f"{b['date']}#{k}" for k in range(1, b["calls"] + 1)}
    have = {x["reservation"] for x in ledger(distill) if str(x.get("reservation")).startswith(b["date"] + "#")}
    return b, want, have


def _rows(embedder, path, texts, lane="knowledge", source_type="docs", file_hash="fh1", project="proj"):
    """One document's rows, as the indexer hands them to the store."""
    from mainframe.core.indexer import DocRows
    from mainframe.core.paths import chunk_key, doc_id
    did = doc_id(path)
    embs = embedder.embed(texts)
    return DocRows(doc_id=did, doc_path=path, rows=[{
        "chunk_key": chunk_key(did, i), "doc_id": did, "doc_path": path, "project": project,
        "lane": lane, "source_type": source_type, "file_hash": file_hash, "content_hash": f"c{i}",
        "text": t, "heading": "H", "chunk_index": i, "char_start": 0, "char_end": len(t),
        "token_count": len(t.split()), "vector": e, "authored_at": "2026-01-01T00:00:00",
        "indexed_at": "2026-01-01T00:00:00",
    } for i, (t, e) in enumerate(zip(texts, embs))])


def link_dir(target: Path, link: Path):
    """A directory link, by whatever mechanism this machine allows. A Windows
    junction needs no privilege, which is exactly why it is the realistic
    containment threat here."""
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return
    except (ImportError, AttributeError, OSError):
        pass
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"cannot create a directory link here: {e}")


def wait_for(predicate, within: float) -> bool:
    """Poll until `predicate` holds or `within` seconds pass; say whether it did."""
    end = time.monotonic() + within
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def load_script(name: str, rel: str):
    """A fresh import of a script that is no package's module, by its path in the repository."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
