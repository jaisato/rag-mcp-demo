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
#: Máximo de ingestas en curso que se excluyen en la propia consulta vectorial.
MAX_PENDING_GENERATIONS = 1000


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


def _pending_generations(client: Any) -> set[str]:
    """`gen` de las ingestas en curso (registro con complete=false); son pocas."""
    meta = f"{settings.qdrant_collection}_sources"
    if not hasattr(client, "scroll") or not client.collection_exists(meta):
        return set()
    records, _ = client.scroll(
        meta,
        scroll_filter=qm.Filter(must=[qm.FieldCondition(key="complete", match=qm.MatchValue(value=False))]),
        limit=MAX_PENDING_GENERATIONS,
        with_payload=["gen"],
    )
    return {str(r.payload["gen"]) for r in records if r.payload and r.payload.get("gen")}


def doc_search(query: str, k: int = 5, source: str | None = None) -> dict[str, Any]:
    vector = embedder().encode(query, normalize_embeddings=True).tolist()
    must = []
    if source:
        must.append(qm.FieldCondition(key="source", match=qm.MatchValue(value=source)))
    client = qdrant()
    limit = max(k * 3, k)
    page_size = max(limit * 4, 50)
    # Las generaciones en curso (registro pendiente, escrito antes que sus puntos)
    # se excluyen ya en la consulta vectorial; el post-filtro por registro
    # confirmado queda como red de seguridad para puntos sin registro (p. ej. una
    # ingesta que murió antes de escribirlo).
    pending = _pending_generations(client)
    must_not = [qm.FieldCondition(key="gen", match=qm.MatchAny(any=sorted(pending)))] if pending else None
    query_filter = qm.Filter(must=must or None, must_not=must_not) if (must or must_not) else None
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
