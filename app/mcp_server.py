from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from agent import answer
from mcp_tools import doc_search
from models import AskRequest, DocumentSearchInput
from observability import REQUESTS, SEARCH_LATENCY

mcp = FastMCP("rag-mcp-demo")


@mcp.tool(
    name="doc_search",
    description="Busca fragmentos relevantes en la colección vectorial Qdrant con reranking opcional.",
)
def doc_search_tool(query: str, k: int = 5, source: str | None = None) -> dict[str, Any]:
    REQUESTS.labels(endpoint="mcp.doc_search").inc()
    validated = DocumentSearchInput(query=query, k=k, source=source)
    with SEARCH_LATENCY.time():
        return doc_search(**validated.model_dump())


@mcp.tool(
    name="ask_rag",
    description="Responde preguntas citando fragmentos verificados de la base documental.",
)
def ask_rag_tool(question: str, k: int = 5) -> dict[str, Any]:
    REQUESTS.labels(endpoint="mcp.ask_rag").inc()
    req = AskRequest(question=question, k=k)
    return answer(req.question, req.k)


if __name__ == "__main__":
    mcp.run(transport="stdio")
