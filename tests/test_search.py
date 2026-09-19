from pathlib import Path
import sys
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
