import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from agent import answer
from mcp_server import mcp as mcp_server
from mcp_tools import doc_search
from models import AskRequest, AskResponse, DocumentSearchInput, ToolInvokeRequest
from observability import REQUESTS, SEARCH_LATENCY, metrics_response, setup_otel

__all__ = ["app", "mcp_server"]

logger = logging.getLogger(__name__)

app = FastAPI(title="RAG MCP Demo", version="1.0.0")
setup_otel(app)


@app.exception_handler(ResponseHandlingException)
@app.exception_handler(UnexpectedResponse)
async def vector_store_unavailable(request: Request, exc: Exception) -> JSONResponse:
    # Qdrant caído (ResponseHandlingException envuelve el error de conexión) o
    # colección aún sin crear (UnexpectedResponse 404 antes de la primera
    # ingesta): antes salía un 500 genérico con traza. Es una dependencia no
    # disponible, no un bug de la API: 503 y el detalle solo en el log, porque
    # el texto de la excepción lleva la URL interna de Qdrant.
    logger.error("Vector store error on %s: %r", request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": "Vector store unavailable"})


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metrics")
def metrics():
    return metrics_response()

@app.post("/tool.invoke")
def tool_invoke(req: ToolInvokeRequest):
    REQUESTS.labels(endpoint="tool.invoke").inc()
    if req.tool != "doc_search":
        raise HTTPException(status_code=404, detail=f"Unknown tool: {req.tool}")
    try:
        search = DocumentSearchInput.model_validate(req.input)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_context=False)) from exc
    with SEARCH_LATENCY.time():
        output = doc_search(**search.model_dump())
    return {"result": {"output": output}}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    REQUESTS.labels(endpoint="ask").inc()
    return answer(req.question, req.k)
