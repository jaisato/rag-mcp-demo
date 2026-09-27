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


def active_pointer_id(source: str) -> str:
    """Id del puntero activo del fichero; debe coincidir con `ingest/reconcile.py`."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"active:{source}"))


def _active_generations(client: Any, sources: set[str]) -> dict[str, str]:
    """`active_gen` por `source` (solo los que tienen puntero) en `<colección>_sources`."""
    if not sources or not hasattr(client, "collection_exists"):
        return {}
    meta = f"{settings.qdrant_collection}_sources"
    if not client.collection_exists(meta):
        return {}
    records = client.retrieve(meta, ids=[active_pointer_id(s) for s in sources], with_payload=True)
    return {
        r.payload["source"]: r.payload.get("active_gen")
        for r in records
        if r.payload and r.payload.get("source")
    }


def _pending_generations(client: Any) -> set[str]:
    """`gen` de las ingestas en curso (marcadores pendientes que no son la activa); son pocas."""
    meta = f"{settings.qdrant_collection}_sources"
    if not hasattr(client, "scroll") or not client.collection_exists(meta):
        return set()
    records, _ = client.scroll(
        meta,
        scroll_filter=qm.Filter(must=[qm.FieldCondition(key="kind", match=qm.MatchValue(value="pending"))]),
        limit=MAX_PENDING_GENERATIONS,
        with_payload=["gen", "source"],
    )
    pairs = {(r.payload.get("source"), str(r.payload["gen"])) for r in records if r.payload and r.payload.get("gen")}
    # Un marcador que quedó sin borrar tras confirmar no debe ocultar la generación activa.
    active = _active_generations(client, {src for src, _ in pairs if src})
    return {gen for src, gen in pairs if active.get(src) != gen}


def doc_search(query: str, k: int = 5, source: str | None = None) -> dict[str, Any]:
    vector = embedder().encode(query, normalize_embeddings=True).tolist()
    must = []
    if source:
        must.append(qm.FieldCondition(key="source", match=qm.MatchValue(value=source)))
    client = qdrant()
    limit = max(k * 3, k)
    page_size = max(limit * 4, 50)
    # Las generaciones en curso (marcador pendiente, escrito antes que sus puntos)
    # se excluyen ya en la consulta vectorial; el post-filtro por puntero activo
    # queda como red de seguridad (p. ej. restos de una ingesta que murió).
    pending = _pending_generations(client)
    must_not = [qm.FieldCondition(key="gen", match=qm.MatchAny(any=sorted(pending)))] if pending else None
    query_filter = qm.Filter(must=must or None, must_not=must_not) if (must or must_not) else None
    active: dict[str, str] = {}
    checked: set[str | None] = set()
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
        new_sources = {(h.payload or {}).get("source") for h in hits} - checked
        active.update(_active_generations(client, {x for x in new_sources if x}))
        checked |= new_sources
        for h in hits:
            payload = h.payload or {}
            # Una sola generación visible por fichero: la del puntero activo; los
            # puntos antiguos (sin `gen`) solo si el fichero aún no tiene puntero.
            src = payload.get("source")
            if src in active:
                if payload.get("gen") != active[src]:
                    continue
            elif payload.get("gen"):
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
