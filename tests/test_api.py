import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Headers
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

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


def test_fastmcp_server_exposes_doc_search_and_ask_rag(monkeypatch):
    import asyncio

    import mcp_server

    monkeypatch.setattr(
        mcp_server,
        "doc_search",
        lambda query, k=5, source=None: {
            "items": [{"text": f"Fragmento sobre {query}", "score": 0.9, "source": "doc.md", "cursor": {"page": 1, "chunk_id": "c1"}}]
        },
    )
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in tools}
    assert {"doc_search", "ask_rag"} <= names

    res = asyncio.run(mcp_server.mcp.call_tool("doc_search", {"query": "arquitectura", "k": 2}))
    content = res[0] if isinstance(res, tuple) else res
    assert content and "Fragmento sobre arquitectura" in content[0].text


def test_agent_supports_hf_provider_when_configured(monkeypatch):
    import agent

    monkeypatch.setattr(
        agent,
        "doc_search",
        lambda query, k=5: {
            "items": [{"text": "Evidencia verificada", "score": 0.95, "source": "manual.pdf", "cursor": {"page": 2, "chunk_id": "c2"}}]
        },
    )
    monkeypatch.setattr(agent.settings, "llm_provider", "hf")
    monkeypatch.setattr(agent, "_generate_hf", lambda model_id, question, body, max_new_tokens=180: "Síntesis generativa HF.")
    res = agent.answer("¿Qué dice el manual?", k=1)
    assert "Síntesis generativa HF." in res["answer"]
    assert res["citations"][0]["source"] == "manual.pdf"


def test_vector_store_errors_are_503_without_internal_details(monkeypatch):
    from httpx import Headers
    from qdrant_client.http.exceptions import (
        ResponseHandlingException,
        UnexpectedResponse,
    )

    import main

    def down(**_kwargs):
        raise ResponseHandlingException(ConnectionError("[Errno 111] Connection refused: http://qdrant:6333"))

    def missing_collection(**_kwargs):
        raise UnexpectedResponse(404, "Not Found", b'{"status":{"error":"Collection `docs` doesn\'t exist!"}}', Headers())

    local = TestClient(main.app, raise_server_exceptions=False)
    for failure in (down, missing_collection):
        monkeypatch.setattr(main, "doc_search", failure)
        r = local.post("/tool.invoke", json={"tool": "doc_search", "input": {"query": "hola"}})
        assert r.status_code == 503
        assert r.json() == {"detail": "Vector store unavailable"}
        assert "qdrant" not in r.text

    import agent

    monkeypatch.setattr(agent, "doc_search", lambda question, k=5: down())
    r = local.post("/ask", json={"question": "hola mundo"})
    assert r.status_code == 503


@pytest.mark.parametrize(
    "failure",
    [
        lambda: ResponseHandlingException(ConnectionError("[Errno 111] Connection refused: http://qdrant:6333")),
        lambda: UnexpectedResponse(404, "Not Found", b'{"status":{"error":"Collection `docs` doesn\'t exist!"}}', Headers()),
    ],
)
def test_fastmcp_tools_hide_vector_store_details(monkeypatch, failure):
    import asyncio

    from mcp.server.fastmcp.exceptions import ToolError

    import agent
    import mcp_server

    def down(*_args, **_kwargs):
        raise failure()

    # Las tools MCP no pasan por el exception handler HTTP: el ToolError llevaba
    # la URL interna de Qdrant.
    monkeypatch.setattr(mcp_server, "doc_search", down)
    monkeypatch.setattr(agent, "doc_search", down)
    for tool, arguments in (("doc_search", {"query": "hola"}), ("ask_rag", {"question": "hola mundo"})):
        with pytest.raises(ToolError) as info:
            asyncio.run(mcp_server.mcp.call_tool(tool, arguments))
        assert str(info.value).endswith(mcp_server.VECTOR_STORE_UNAVAILABLE)
        assert "qdrant" not in str(info.value)


def test_otlp_exporter_is_not_forced_insecure_and_can_be_disabled(monkeypatch):
    import observability

    captured = {}

    class FakeExporter:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(observability, "OTLPSpanExporter", FakeExporter)
    monkeypatch.delenv("OTEL_TRACES_EXPORTER", raising=False)
    assert isinstance(observability.build_span_exporter(), FakeExporter)
    # Antes insecure=True: un endpoint sin esquema salía en claro en vez de con TLS.
    assert "insecure" not in captured
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "none")
    assert observability.build_span_exporter() is None


def test_scheme_less_otlp_endpoint_uses_tls(monkeypatch):
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

    import observability

    monkeypatch.delenv("OTEL_TRACES_EXPORTER", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_INSECURE", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_INSECURE", raising=False)
    monkeypatch.setattr(observability.settings, "otel_exporter_otlp_endpoint", "collector.example.com:4317")
    exporter = observability.build_span_exporter()
    try:
        assert isinstance(exporter, OTLPSpanExporter) and exporter._insecure is False
    finally:
        exporter.shutdown()


def test_prod_compose_disables_trace_export_by_default():
    compose = (Path(__file__).resolve().parents[1] / "docker-compose.prod.yml").read_text(encoding="utf-8")
    assert "OTEL_TRACES_EXPORTER: ${OTEL_TRACES_EXPORTER:-none}" in compose


def test_hf_prompt_keeps_the_question_within_the_model_input(monkeypatch):
    # El tokenizador de flan-t5 trunca por la derecha a 512 tokens. Con la pregunta al
    # final, detrás de k fragmentos de hasta 900 caracteres, el modelo no la veía nunca.
    import agent

    seen = {}

    class CharTokenizer:  # un token por carácter, trunca por la derecha como T5
        def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
            if truncation and max_length is not None:
                text = text[:max_length]
            seen["model_input"] = text
            return {"input_ids": text}

        def decode(self, ids, skip_special_tokens=True):
            return "Respuesta generada."

    class EchoModel:
        def generate(self, input_ids, max_new_tokens):
            return [input_ids]

    monkeypatch.setattr(agent, "_hf_seq2seq", lambda model_id: (CharTokenizer(), EchoModel()))
    long_items = [
        {"text": f"Fragmento {i}: " + "contexto " * 120, "score": 0.9, "source": "doc.md", "cursor": {"page": i, "chunk_id": f"c{i}"}}
        for i in range(1, 6)
    ]
    monkeypatch.setattr(agent, "doc_search", lambda query, k=5: {"items": long_items})
    monkeypatch.setattr(agent.settings, "llm_provider", "hf")

    res = agent.answer("¿Cuál es el plazo de entrega?", k=5)

    assert "Respuesta generada." in res["answer"]
    assert "¿Cuál es el plazo de entrega?" in seen["model_input"]
    assert seen["model_input"].startswith("Pregunta: ¿Cuál es el plazo de entrega?")
    assert "Fragmento 1:" in seen["model_input"]


def test_hf_a_question_that_leaves_no_room_for_context_answers_extractively(monkeypatch):
    # Con la pregunta delante y el truncado por la derecha, una pregunta que llena la
    # entrada del modelo se llevaba el contexto entero: el modelo "sintetizaba" a partir de
    # la pregunta sola y la respuesta salía con las fuentes al lado sin haberlas visto.
    import agent

    model_inputs = []

    class CharTokenizer:  # un token por carácter, trunca por la derecha como T5
        def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
            if truncation and max_length is not None:
                text = text[:max_length]
            return {"input_ids": text}

        def decode(self, ids, skip_special_tokens=True):
            return "Respuesta generada."

    class RecordingModel:
        def generate(self, input_ids, max_new_tokens):
            model_inputs.append(input_ids)
            return [input_ids]

    monkeypatch.setattr(agent, "_hf_seq2seq", lambda model_id: (CharTokenizer(), RecordingModel()))
    items = [{"text": "El plazo de entrega es de seis meses.", "score": 0.9, "source": "pliego.pdf", "cursor": {"page": 3, "chunk_id": "c3"}}]
    monkeypatch.setattr(agent, "doc_search", lambda query, k=5: {"items": items})
    monkeypatch.setattr(agent.settings, "llm_provider", "hf")

    long_question = "Te cuento los antecedentes del contrato. " * 10 + "¿Cuál es el plazo de entrega?"
    assert len(agent._hf_prompt(long_question, "")) > agent.HF_MAX_INPUT_TOKENS // 2
    res = agent.answer(long_question, k=5)

    assert model_inputs == []
    assert res["answer"].startswith("Respuesta basada exclusivamente en los fragmentos recuperados")
    assert "El plazo de entrega es de seis meses." in res["answer"]

    # Una pregunta normal con el mismo contexto sí genera, y el modelo ve el contexto.
    res = agent.answer("¿Cuál es el plazo de entrega?", k=5)
    assert "Respuesta generada." in res["answer"]
    assert "El plazo de entrega es de seis meses." in model_inputs[-1]
