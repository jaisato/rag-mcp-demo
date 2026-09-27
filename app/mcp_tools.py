from __future__ import annotations

import uuid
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

#: Máximo de resultados que una búsqueda examina al descartar generaciones sin confirmar.
MAX_SCANNED_HITS = 2000


def generation_record_id(source: str, gen: str) -> str:
    """Id del registro de generación; debe coincidir con `ingest/reconcile.py`."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"source-gen:{source}#{gen}"))


def _committed_generations(client: Any, pairs: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """(source, gen) con registro `complete: true` en `<colección>_sources`."""
    if not pairs:
        return set()
    meta = f"{settings.qdrant_collection}_sources"
    if not client.collection_exists(meta):
        return set()
    records = client.retrieve(meta, ids=[generation_record_id(s, g) for s, g in pairs], with_payload=True)
    return {
        (r.payload.get("source"), r.payload.get("gen"))
        for r in records
        if r.payload and r.payload.get("complete") is True
    }


def doc_search(query: str, k: int = 5, source: str | None = None) -> dict[str, Any]:
    vector = embedder().encode(query, normalize_embeddings=True).tolist()
    must = []
    if source:
        must.append(qm.FieldCondition(key="source", match=qm.MatchValue(value=source)))
    client = qdrant()
    limit = max(k * 3, k)
    page_size = max(limit * 4, 50)
    query_filter = qm.Filter(must=must) if must else None
    committed: set[tuple[str, str]] = set()
    checked: set[tuple[str, str]] = set()
    items = []
    offset = 0
    # Pagina filtrando sobre la marcha: muchos puntos sin confirmar entre los más
    # cercanos no deben dejar la respuesta vacía. Tope de coste: MAX_SCANNED_HITS.
    while len(items) < limit and offset < MAX_SCANNED_HITS:
        size = min(page_size, MAX_SCANNED_HITS - offset)
        options = {
            "collection_name": settings.qdrant_collection,
            "limit": size,
            "offset": offset,
            "query_filter": query_filter,
            "with_payload": True,
        }
        if hasattr(client, "query_points"):
            hits = client.query_points(query=vector, **options).points
        else:
            hits = client.search(query_vector=vector, **options)
        pending = {
            ((h.payload or {}).get("source"), (h.payload or {}).get("gen"))
            for h in hits
            if (h.payload or {}).get("gen")
        } - checked
        committed |= _committed_generations(client, pending)
        checked |= pending
        for h in hits:
            payload = h.payload or {}
            # Visibles: puntos antiguos (sin `gen`) y generaciones con registro confirmado.
            if payload.get("gen") and (payload.get("source"), payload.get("gen")) not in committed:
                continue
            items.append({
                "text": payload.get("text", ""),
                "score": float(h.score),
                "source": payload.get("source", "unknown"),
                "cursor": {"page": payload.get("page"), "chunk_id": payload.get("chunk_id")},
            })
            if len(items) >= limit:
                break
        if len(hits) < size:
            break
        offset += size
    ce = reranker()
    if ce and len(items) > 1:
        scores = ce.predict([(query, it["text"]) for it in items])
        for it, score in zip(items, scores):
            it["score"] = float(score)
        items.sort(key=lambda x: x["score"], reverse=True)
    return {"items": items[:k]}
