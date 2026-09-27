import sys
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
from reconcile import legacy_sources, purge_file, purge_legacy


def _client_with(points):
    c = QdrantClient(":memory:")
    c.create_collection("docs", vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
    c.upsert("docs", points=[
        qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)), vector=[0.1, 0.2], payload={"source": src, "chunk_id": cid})
        for src, cid in points
    ])
    return c


def _sources(c):
    pts, _ = c.scroll("docs", limit=100, with_payload=True)
    return sorted(p.payload["chunk_id"] for p in pts)


def test_legacy_basename_points_are_removed_on_upgrade():
    c = _client_with([("a.md", "a.md:1:0"), ("b.md", "b.md:1:0"), ("top.md", "top.md:1:0")])
    purge_legacy(c, "docs", ["x/a.md", "y/b.md", "top.md"])
    assert _sources(c) == ["top.md:1:0"]


def test_top_level_namesake_is_not_treated_as_legacy():
    assert legacy_sources(["a.md", "x/a.md", "y/b.md"]) == ["b.md"]


def test_purge_file_drops_stale_chunks_of_that_source_only():
    c = _client_with([("x/a.md", "x/a.md:1:0"), ("x/a.md", "x/a.md:1:5"), ("y/a.md", "y/a.md:1:0")])
    purge_file(c, "docs", "x/a.md")
    assert _sources(c) == ["y/a.md:1:0"]
