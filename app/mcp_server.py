from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from mcp.server.fastmcp import FastMCP
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from agent import answer
from mcp_tools import doc_search
from models import AskRequest, DocumentSearchInput
from observability import REQUESTS, SEARCH_LATENCY

logger = logging.getLogger(__name__)

VECTOR_STORE_UNAVAILABLE = "Vector store unavailable"

mcp = FastMCP("rag-mcp-demo")


@contextmanager
def vector_store_errors(tool: str) -> Iterator[None]:
    """Qdrant caído o colección inexistente: al cliente MCP solo le llega un mensaje genérico.

    Las tools no pasan por el exception handler de la API HTTP y el texto de
    estas excepciones lleva la URL interna de Qdrant ("Connection refused:
    http://qdrant:6333"), que salía dentro del ToolError. El detalle se queda
    en el log, igual que hace main.py.
    """
    try:
        yield
    except (ResponseHandlingException, UnexpectedResponse) as exc:
        logger.error("Vector store error on %s: %r", tool, exc)
        raise RuntimeError(VECTOR_STORE_UNAVAILABLE) from exc


@mcp.tool(
    name="doc_search",
    description="Busca fragmentos relevantes en la colección vectorial Qdrant con reranking opcional.",
)
def doc_search_tool(query: str, k: int = 5, source: str | None = None) -> dict[str, Any]:
    REQUESTS.labels(endpoint="mcp.doc_search").inc()
    validated = DocumentSearchInput(query=query, k=k, source=source)
    with SEARCH_LATENCY.time(), vector_store_errors("doc_search"):
        return doc_search(**validated.model_dump())


@mcp.tool(
    name="ask_rag",
    description="Responde preguntas citando fragmentos verificados de la base documental.",
)
def ask_rag_tool(question: str, k: int = 5) -> dict[str, Any]:
    REQUESTS.labels(endpoint="mcp.ask_rag").inc()
    req = AskRequest(question=question, k=k)
    with vector_store_errors("ask_rag"):
        return answer(req.question, req.k)


if __name__ == "__main__":
    mcp.run(transport="stdio")
