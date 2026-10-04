import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"



def test_invalid_search_inputs_are_rejected_before_model_loading():
    for data in [{"query": "hello", "k": -1}, {"k": 5}, {"query": "hello", "unexpected": True}]:
        response = client.post("/tool.invoke", json={"tool": "doc_search", "input": data})
        assert response.status_code == 422


def test_ask_rejects_invalid_retrieval_limits():
    for k in [0, -1, 101]:
        assert client.post("/ask", json={"question": "hello", "k": k}).status_code == 422
