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


def _reconcile():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
    import reconcile

    return reconcile


def test_pointer_id_matches_ingest():
    assert mcp_tools.active_pointer_id("a.md") == _reconcile().active_pointer_id("a.md")


def test_search_shows_legacy_until_first_commit_then_only_active(monkeypatch):
    from qdrant_client.http import models as qm

    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    client.upsert("docs", points=[
        qm.PointStruct(id=1, vector=[1.0, 0.0], payload={"text": "antiguo-a", "source": "a"}),
        qm.PointStruct(id=2, vector=[1.0, 0.0], payload={"text": "antiguo-b", "source": "b"}),
    ])
    seen_during_ingest = []

    def items():
        yield from _ingest_items("a", ["nuevo-1"])
        seen_during_ingest.append(_texts())
        yield "a:1:1b", [1.0, 0.0], {"source": "a", "chunk_id": "a:1:1b", "text": "nuevo-2"}

    reconcile.replace_source(client, "docs", "a", items(), batch_size=1)
    assert seen_during_ingest == [["antiguo-a", "antiguo-b"]]  # sin confirmar: invisible
    assert _texts() == ["antiguo-b", "nuevo-1", "nuevo-2"]
    assert _texts(source="a") == ["nuevo-1", "nuevo-2"]


def test_only_active_generation_visible_even_before_cleanup(monkeypatch):
    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    reconcile.replace_source(client, "docs", "a", _ingest_items("a", ["v1"]))

    class NoCleanup:
        def __getattr__(self, name):
            return getattr(client, name)

        def delete(self, *a, **k):
            raise RuntimeError("limpieza falla")

    reconcile.replace_source(NoCleanup(), "docs", "a", _ingest_items("a", ["v2"]))
    pts, _ = client.scroll("docs", limit=10, with_payload=True)
    assert sorted(p.payload["text"] for p in pts) == ["v1", "v2"]  # ambas generaciones siguen
    assert _texts() == ["v2"]  # pero solo la activa es visible


def test_reingest_without_text_keeps_document_searchable(monkeypatch):
    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    reconcile.replace_source(client, "docs", "scan.pdf", _ingest_items("scan.pdf", ["texto ocr"]))
    reconcile.replace_source(client, "docs", "scan.pdf", iter(()))  # p. ej. sin --ocr: 0 fragmentos
    assert _texts() == ["texto ocr"]
    assert _texts(source="scan.pdf") == ["texto ocr"]


def test_unverifiable_commit_keeps_points_invisible(monkeypatch):
    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    reconcile.replace_source(client, "docs", "a", _ingest_items("a", ["v1"]))
    meta = reconcile.meta_collection("docs")

    class Flaky:
        def __getattr__(self, name):
            return getattr(client, name)

        committing = False

        def upsert(self, collection_name, *a, **k):
            points = k.get("points") or []
            if collection_name == meta and points and points[0].payload.get("kind") == "active":
                self.committing = True
                raise TimeoutError("respuesta perdida")
            return client.upsert(collection_name, *a, **k)

        def retrieve(self, *a, **k):
            if self.committing:
                raise ConnectionError("no se puede releer")
            return client.retrieve(*a, **k)

    with pytest.raises(TimeoutError):
        reconcile.replace_source(Flaky(), "docs", "a", _ingest_items("a", ["v2"]))
    assert _texts() == ["v1"]


def test_committed_hits_found_behind_many_uncommitted_neighbors(monkeypatch):
    from qdrant_client.http import models as qm

    client = _search_env(monkeypatch)
    # 300 puntos sin confirmar más cercanos a la consulta que el único visible.
    client.upsert("docs", points=[
        qm.PointStruct(id=i, vector=[1.0, 0.0], payload={"text": f"sin-confirmar-{i}", "source": "a", "gen": "x"})
        for i in range(1, 301)
    ])
    client.upsert("docs", points=[qm.PointStruct(id=999, vector=[0.6, 0.8], payload={"text": "visible", "source": "b"})])
    assert _texts() == ["visible"]


def test_pending_generation_excluded_in_vector_query(monkeypatch):
    from qdrant_client.http import models as qm

    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    meta = reconcile._ensure_meta(client, "docs")
    # Marcador pendiente de una ingesta en curso de "a".
    client.upsert(meta, points=[qm.PointStruct(
        id=reconcile._pending_id("a", "x"), vector=[1.0], payload={"kind": "pending", "source": "a", "gen": "x"}
    )])
    # 3000 puntos de esa ingesta, más cercanos que el único visible (por encima del tope).
    for start in range(0, 3000, 500):
        client.upsert("docs", points=[
            qm.PointStruct(id=i + 1, vector=[1.0, 0.0], payload={"text": f"pendiente-{i}", "source": "a", "gen": "x"})
            for i in range(start, start + 500)
        ])
    client.upsert("docs", points=[qm.PointStruct(id=9999, vector=[0.6, 0.8], payload={"text": "visible", "source": "b"})])
    assert _texts() == ["visible"]


def _inactive_leftovers_env(monkeypatch):
    """Fichero "a" con puntero a g2 y 3000 restos más cercanos de g1 (limpieza fallida)."""
    from qdrant_client.http import models as qm

    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    meta = reconcile._ensure_meta(client, "docs")
    client.upsert(meta, points=[qm.PointStruct(
        id=reconcile.active_pointer_id("a"), vector=[1.0], payload={"kind": "active", "source": "a", "active_gen": "g2"}
    )])
    for start in range(0, 3000, 500):
        client.upsert("docs", points=[
            qm.PointStruct(id=i + 1, vector=[1.0, 0.0], payload={"text": f"inactivo-{i}", "source": "a", "gen": "g1"})
            for i in range(start, start + 500)
        ])
    client.upsert("docs", points=[
        qm.PointStruct(id=9001, vector=[0.6, 0.8], payload={"text": "activo", "source": "a", "gen": "g2"}),
        qm.PointStruct(id=9002, vector=[0.5, 0.86], payload={"text": "antiguo-a", "source": "a"}),
        qm.PointStruct(id=9003, vector=[0.5, 0.86], payload={"text": "antiguo-b", "source": "b"}),
    ])
    return client


def test_inactive_leftovers_do_not_hide_active_hits(monkeypatch):
    _inactive_leftovers_env(monkeypatch)
    # Puntero en "a": oculta su punto antiguo; "b" sin puntero: su antiguo es visible.
    assert _texts() == ["activo", "antiguo-b"]


def test_inactive_leftovers_do_not_hide_active_hits_with_source(monkeypatch):
    _inactive_leftovers_env(monkeypatch)
    assert _texts(source="a") == ["activo"]
    assert _texts(source="b") == ["antiguo-b"]


def test_fallback_scan_continues_past_cap_until_first_hit(monkeypatch):
    _inactive_leftovers_env(monkeypatch)
    monkeypatch.setattr(mcp_tools, "MAX_POINTERS_IN_FILTER", 0)  # fuerza el modo de respaldo
    assert _texts() == ["activo", "antiguo-b"]


def test_fallback_scan_collects_k_hits_past_many_inactive_leftovers(monkeypatch):
    from qdrant_client.http import models as qm

    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    meta = reconcile._ensure_meta(client, "docs")
    client.upsert(meta, points=[qm.PointStruct(
        id=reconcile.active_pointer_id("a"), vector=[1.0], payload={"kind": "active", "source": "a", "active_gen": "g2"}
    )])
    # 1 visible muy cercano, luego 2500 restos inactivos, luego 4 visibles lejanos.
    client.upsert("docs", points=[qm.PointStruct(id=1, vector=[1.0, 0.0], payload={"text": "cerca", "source": "a", "gen": "g2"})])
    for start in range(0, 2500, 500):
        client.upsert("docs", points=[
            qm.PointStruct(id=10 + i, vector=[0.95, 0.31], payload={"text": f"inactivo-{i}", "source": "a", "gen": "g1"})
            for i in range(start, start + 500)
        ])
    client.upsert("docs", points=[
        qm.PointStruct(id=9000 + i, vector=[0.3, 0.95], payload={"text": f"lejos-{i}", "source": "a", "gen": "g2"})
        for i in range(4)
    ])
    monkeypatch.setattr(mcp_tools, "MAX_POINTERS_IN_FILTER", 0)  # modo de respaldo
    assert _texts() == ["cerca", "lejos-0", "lejos-1", "lejos-2", "lejos-3"]


def test_search_retries_when_pointer_changes_mid_query(monkeypatch):
    from qdrant_client.http import models as qm

    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    meta = reconcile._ensure_meta(client, "docs")

    def set_pointer(gen):
        client.upsert(meta, points=[qm.PointStruct(
            id=reconcile.active_pointer_id("a"), vector=[1.0], payload={"kind": "active", "source": "a", "active_gen": gen}
        )])

    set_pointer("g1")
    client.upsert("docs", points=[
        qm.PointStruct(id=1, vector=[1.0, 0.0], payload={"text": "v1", "source": "a", "gen": "g1"}),
        qm.PointStruct(id=2, vector=[1.0, 0.0], payload={"text": "v2", "source": "a", "gen": "g2"}),
    ])
    calls = []

    class Switching:
        def __getattr__(self, name):
            return getattr(client, name)

        def query_points(self, *a, **k):
            if not calls:
                set_pointer("g2")  # otra ingesta confirma mientras se consulta
            calls.append(1)
            return client.query_points(*a, **k)

    monkeypatch.setattr(mcp_tools, "qdrant", lambda: Switching())
    assert _texts() == ["v2"]
    assert _texts(source="a") == ["v2"]
    assert len(calls) >= 2


def _legacy_first_commit_env(monkeypatch, *, on="query"):
    """Fuente "a" solo con puntos antiguos (sin puntero); su primera generación está
    escrita y se confirma durante la primera consulta."""
    from qdrant_client.http import models as qm

    reconcile = _reconcile()
    client = _search_env(monkeypatch)
    meta = reconcile._ensure_meta(client, "docs")
    client.upsert(meta, points=[qm.PointStruct(  # otra fuente con puntero
        id=reconcile.active_pointer_id("z"), vector=[1.0], payload={"kind": "active", "source": "z", "active_gen": "gz"}
    )])
    client.upsert("docs", points=[
        qm.PointStruct(id=1, vector=[1.0, 0.0], payload={"text": "antiguo", "source": "a"}),
        qm.PointStruct(id=2, vector=[1.0, 0.0], payload={"text": "nuevo", "source": "a", "gen": "g1"}),
    ])
    calls = []
    committed = []

    def commit():
        if not committed:
            committed.append(1)
            client.upsert(meta, points=[qm.PointStruct(
                id=reconcile.active_pointer_id("a"), vector=[1.0],
                payload={"kind": "active", "source": "a", "active_gen": "g1"},
            )])

    class Committing:
        def __getattr__(self, name):
            return getattr(client, name)

        def query_points(self, *a, **k):
            result = client.query_points(*a, **k)
            if on == "query":
                commit()
            calls.append(1)
            return result

        def retrieve(self, *a, **k):
            result = client.retrieve(*a, **k)
            # Modo respaldo: confirma justo después de que el post-filtro lea los
            # punteros de las fuentes examinadas ("a" aún sin puntero).
            if on == "pointer-read" and calls and reconcile.active_pointer_id("a") in k.get("ids", a[1] if len(a) > 1 else []):
                commit()
            return result

    monkeypatch.setattr(mcp_tools, "qdrant", lambda: Committing())
    return calls


def test_first_commit_of_legacy_source_mid_search_retries_exact(monkeypatch):
    calls = _legacy_first_commit_env(monkeypatch)
    assert _texts() == ["nuevo"]
    assert len(calls) >= 2


def test_first_commit_of_legacy_source_mid_search_retries_source(monkeypatch):
    calls = _legacy_first_commit_env(monkeypatch)
    assert _texts(source="a") == ["nuevo"]
    assert len(calls) >= 2


def test_first_commit_of_legacy_source_mid_search_retries_fallback(monkeypatch):
    calls = _legacy_first_commit_env(monkeypatch, on="pointer-read")
    monkeypatch.setattr(mcp_tools, "MAX_POINTERS_IN_FILTER", 0)
    assert _texts() == ["nuevo"]
    assert len(calls) >= 2
