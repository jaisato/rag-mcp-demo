from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolInvokeRequest(BaseModel):
    tool: str
    input: dict[str, Any]

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    k: int = Field(default=5, ge=1, le=100)

class Citation(BaseModel):
    source: str
    page: int | None = None
    chunk_id: str | None = None

class SearchItem(BaseModel):
    text: str
    score: float
    source: str
    cursor: dict[str, Any]

class SearchOutput(BaseModel):
    items: list[SearchItem]

class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    items: list[SearchItem]

class DocumentSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=100)
    source: str | None = None
