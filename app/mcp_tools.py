from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder, SentenceTransformer
from settings import settings


@lru_cache(maxsize=1)
def embedder() -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)

@lru_cache(maxsize=1)
def reranker() -> CrossEncoder | None:
    if not settings.enable_reranker:
        return None
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(settings.reranker_model)
    except Exception:
        return None

@lru_cache(maxsize=1)
def qdrant() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)

def doc_search(query: str, k: int = 5, source: str | None = None) -> dict[str, Any]:
    vector = embedder().encode(query, normalize_embeddings=True).tolist()
    must = []
    if source:
        must.append(qm.FieldCondition(key="source", match=qm.MatchValue(value=source)))
    # Las generaciones en curso de la ingesta (`complete: false`) no son visibles;
    # los puntos antiguos sin el campo sí.
    unpublished = [qm.FieldCondition(key="complete", match=qm.MatchValue(value=False))]
    client = qdrant()
    options = {
        "collection_name": settings.qdrant_collection,
        "limit": max(k * 3, k),
        "query_filter": qm.Filter(must=must or None, must_not=unpublished),
        "with_payload": True,
    }
    if hasattr(client, "query_points"):
        hits = client.query_points(query=vector, **options).points
    else:
        hits = client.search(query_vector=vector, **options)
    items = []
    for h in hits:
        payload = h.payload or {}
        items.append({
            "text": payload.get("text", ""),
            "score": float(h.score),
            "source": payload.get("source", "unknown"),
            "cursor": {"page": payload.get("page"), "chunk_id": payload.get("chunk_id")},
        })
    ce = reranker()
    if ce and len(items) > 1:
        scores = ce.predict([(query, it["text"]) for it in items])
        for it, score in zip(items, scores):
            it["score"] = float(score)
        items.sort(key=lambda x: x["score"], reverse=True)
    return {"items": items[:k]}
