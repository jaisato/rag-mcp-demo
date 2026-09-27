import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import mcp_tools


@pytest.mark.parametrize("modern", [True, False])
def test_qdrant_query_api_compatibility(monkeypatch, modern):
    hit = SimpleNamespace(payload={"text": "evidence", "source": "doc"}, score=0.8)
    call = Mock(return_value=SimpleNamespace(points=[hit]) if modern else [hit])
    client = SimpleNamespace(**{"query_points" if modern else "search": call})
    monkeypatch.setattr(mcp_tools, "qdrant", lambda: client)
    monkeypatch.setattr(mcp_tools, "embedder", lambda: SimpleNamespace(encode=lambda *a, **kw: np.array([1.0, 0.0])))
    monkeypatch.setattr(mcp_tools, "reranker", lambda: None)
    assert mcp_tools.doc_search("question")["items"][0]["text"] == "evidence"
    assert ("query" if modern else "query_vector") in call.call_args.kwargs


def _search_env(monkeypatch):
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm

    client = QdrantClient(":memory:")
    monkeypatch.setattr(mcp_tools.settings, "qdrant_collection", "docs", raising=False)
    client.create_collection("docs", vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
    monkeypatch.setattr(mcp_tools, "qdrant", lambda: client)
    monkeypatch.setattr(mcp_tools, "embedder", lambda: SimpleNamespace(encode=lambda *a, **kw: np.array([1.0, 0.0])))
    monkeypatch.setattr(mcp_tools, "reranker", lambda: None)
    return client


def _texts(**kw):
    return sorted(it["text"] for it in mcp_tools.doc_search("q", k=5, **kw)["items"])


def _ingest_items(source, texts):
    for i, text in enumerate(texts):
        cid = f"{source}:1:{i}"
        yield cid, [1.0, 0.0], {"source": source, "chunk_id": cid, "text": text}


def test_record_id_matches_ingest():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
    import reconcile

    assert mcp_tools.generation_record_id("a.md", "g") == reconcile._record_id("a.md", "g")


def test_search_shows_only_legacy_and_committed_generations(monkeypatch):
    from qdrant_client.http import models as qm

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
    import reconcile

    client = _search_env(monkeypatch)
    client.upsert("docs", points=[qm.PointStruct(id=1, vector=[1.0, 0.0], payload={"text": "antiguo", "source": "b"})])
    # Sin colección de registros: solo cuentan los puntos antiguos.
    client.upsert("docs", points=[
        qm.PointStruct(id=2, vector=[1.0, 0.0], payload={"text": "huerfano", "source": "a", "gen": "x", "gen_ts": 1})
    ])
    assert _texts() == ["antiguo"]
    seen_during_ingest = []

    def during():
        yield from _ingest_items("a", ["nuevo-1"])
        seen_during_ingest.append(_texts())
        yield from _ingest_items("a", ["nuevo-2"])

    def items():
        for n, (cid, vec, payload) in enumerate(during()):
            yield f"{cid}-{n}", vec, payload

    reconcile.replace_source(client, "docs", "a", items(), batch_size=1, gen_ts=5)
    assert seen_during_ingest == [["antiguo"]]  # sin confirmar: invisible
    assert _texts() == ["antiguo", "nuevo-1", "nuevo-2"]
    assert _texts(source="a") == ["nuevo-1", "nuevo-2"]


def test_unverifiable_commit_keeps_points_invisible(monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
    import reconcile

    client = _search_env(monkeypatch)
    reconcile.replace_source(client, "docs", "a", _ingest_items("a", ["v1"]), gen_ts=1)
    meta = reconcile.meta_collection("docs")

    class Flaky:
        def __getattr__(self, name):
            return getattr(client, name)

        def upsert(self, collection_name, *a, **k):
            points = k.get("points") or []
            if collection_name == meta and points and points[0].payload.get("complete") is True:
                raise TimeoutError("respuesta perdida")
            return client.upsert(collection_name, *a, **k)

        def retrieve(self, *a, **k):
            raise ConnectionError("no se puede releer")

    with pytest.raises(TimeoutError):
        reconcile.replace_source(Flaky(), "docs", "a", _ingest_items("a", ["v2"]), gen_ts=2)
    # Los puntos de v2 se conservan pero no aparecen: sin duplicados en la búsqueda.
    assert _texts() == ["v1"]


def test_committed_hits_found_behind_many_uncommitted_neighbors(monkeypatch):
    from qdrant_client.http import models as qm

    client = _search_env(monkeypatch)
    # 300 puntos sin confirmar más cercanos a la consulta que el único visible.
    client.upsert("docs", points=[
        qm.PointStruct(id=i, vector=[1.0, 0.0], payload={"text": f"sin-confirmar-{i}", "source": "a", "gen": "x", "gen_ts": 1})
        for i in range(1, 301)
    ])
    client.upsert("docs", points=[qm.PointStruct(id=999, vector=[0.6, 0.8], payload={"text": "visible", "source": "b"})])
    assert _texts() == ["visible"]


def test_pending_generation_excluded_in_vector_query(monkeypatch):
    from qdrant_client.http import models as qm

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
    import reconcile

    client = _search_env(monkeypatch)
    meta = reconcile._ensure_meta(client, "docs")
    reconcile._write_record(client, meta, "a", "x", 1, complete=False)  # ingesta en curso
    # 3000 puntos de esa ingesta, más cercanos que el único visible (por encima del tope).
    for start in range(0, 3000, 500):
        client.upsert("docs", points=[
            qm.PointStruct(id=i + 1, vector=[1.0, 0.0], payload={"text": f"pendiente-{i}", "source": "a", "gen": "x", "gen_ts": 1})
            for i in range(start, start + 500)
        ])
    client.upsert("docs", points=[qm.PointStruct(id=9999, vector=[0.6, 0.8], payload={"text": "visible", "source": "b"})])
    assert _texts() == ["visible"]
