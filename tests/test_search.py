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


def test_search_hides_unpublished_generations(monkeypatch):
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm

    client = QdrantClient(":memory:")
    monkeypatch.setattr(mcp_tools.settings, "qdrant_collection", "docs", raising=False)
    client.create_collection("docs", vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
    client.upsert("docs", points=[
        qm.PointStruct(id=1, vector=[1.0, 0.0], payload={"text": "publicado", "source": "a", "complete": True}),
        qm.PointStruct(id=2, vector=[1.0, 0.0], payload={"text": "en curso", "source": "a", "complete": False}),
        qm.PointStruct(id=3, vector=[1.0, 0.0], payload={"text": "antiguo", "source": "a"}),
    ])
    monkeypatch.setattr(mcp_tools, "qdrant", lambda: client)
    monkeypatch.setattr(mcp_tools, "embedder", lambda: SimpleNamespace(encode=lambda *a, **kw: np.array([1.0, 0.0])))
    monkeypatch.setattr(mcp_tools, "reranker", lambda: None)
    texts = sorted(it["text"] for it in mcp_tools.doc_search("q", k=5)["items"])
    assert texts == ["antiguo", "publicado"]
    texts = sorted(it["text"] for it in mcp_tools.doc_search("q", k=5, source="a")["items"])
    assert texts == ["antiguo", "publicado"]
