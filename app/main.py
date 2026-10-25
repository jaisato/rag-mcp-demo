from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from agent import answer
from mcp_server import mcp as mcp_server
from mcp_tools import doc_search
from models import AskRequest, AskResponse, DocumentSearchInput, ToolInvokeRequest
from observability import REQUESTS, SEARCH_LATENCY, metrics_response, setup_otel

__all__ = ["app", "mcp_server"]

app = FastAPI(title="RAG MCP Demo", version="1.0.0")
setup_otel(app)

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
