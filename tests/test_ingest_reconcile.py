import sys
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
from reconcile import legacy_sources, purge_legacy, replace_source


def _client_with(points):
    c = QdrantClient(":memory:")
    c.create_collection("docs", vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
    c.upsert("docs", points=[
        qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)), vector=[0.1, 0.2], payload={"source": src, "chunk_id": cid})
        for src, cid in points
    ])
    return c


def _chunk_ids(c):
    pts, _ = c.scroll("docs", limit=100, with_payload=True)
    return sorted(p.payload["chunk_id"] for p in pts)


def _items(source, n):
    for i in range(n):
        cid = f"{source}:1:{i}"
        yield cid, [0.1, 0.2], {"source": source, "chunk_id": cid}


def test_legacy_basename_points_are_removed_on_upgrade():
    c = _client_with([("a.md", "a.md:1:0"), ("b.md", "b.md:1:0"), ("top.md", "top.md:1:0")])
    purge_legacy(c, "docs", ["x/a.md", "y/b.md", "top.md"])
    assert _chunk_ids(c) == ["top.md:1:0"]


def test_top_level_namesake_is_not_treated_as_legacy():
    assert legacy_sources(["a.md", "x/a.md", "y/b.md"]) == ["b.md"]


def test_replace_source_drops_stale_chunks_of_that_source_only():
    c = _client_with([("x/a.md", "x/a.md:1:0"), ("x/a.md", "x/a.md:1:5"), ("y/a.md", "y/a.md:1:0")])
    assert replace_source(c, "docs", "x/a.md", _items("x/a.md", 2)) == 2
    assert _chunk_ids(c) == ["x/a.md:1:0", "x/a.md:1:1", "y/a.md:1:0"]


def test_failing_embedding_keeps_existing_points():
    c = _client_with([("x/a.md", "x/a.md:1:0"), ("x/a.md", "x/a.md:1:5")])

    def failing():
        yield "x/a.md:1:0", [0.1, 0.2], {"source": "x/a.md", "chunk_id": "x/a.md:1:0"}
        raise RuntimeError("embedding failed")

    with pytest.raises(RuntimeError):
        replace_source(c, "docs", "x/a.md", failing())
    assert _chunk_ids(c) == ["x/a.md:1:0", "x/a.md:1:5"]


def test_failure_after_first_batch_leaves_collection_unchanged():
    old = [("x/a.md", f"x/a.md:1:{i}") for i in range(70)]
    c = _client_with(old)
    before = c.retrieve("docs", ids=[str(uuid.uuid5(uuid.NAMESPACE_URL, cid)) for _, cid in old], with_vectors=True)

    def failing():
        for i in range(100):
            if i == 80:
                raise RuntimeError("embedding failed")
            cid = f"x/a.md:1:{i}"
            yield cid, [0.9, 0.1], {"source": "x/a.md", "chunk_id": cid, "text": "nuevo"}

    with pytest.raises(RuntimeError):
        replace_source(c, "docs", "x/a.md", failing())
    after = c.retrieve("docs", ids=[p.id for p in before], with_vectors=True)
    assert len(after) == 70
    assert all("text" not in p.payload for p in after)
    assert c.count("docs").count == 70
