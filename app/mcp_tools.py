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
    except Exception:  # noqa: BLE001  # reranker opcional: si no carga (descarga, torch...), se busca sin reordenar
        return None

@lru_cache(maxsize=1)
def qdrant() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)

#: Intentos de búsqueda si un puntero activo cambia mientras se consulta.
MAX_SEARCH_ATTEMPTS = 3
#: Máximo de ingestas en curso que se excluyen en la propia consulta vectorial.
MAX_PENDING_GENERATIONS = 1000
#: Máximo de punteros activos con los que se construye el filtro de visibilidad en
#: la propia consulta; por encima se recurre al escaneo con post-filtro.
MAX_POINTERS_IN_FILTER = 1000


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


def _no_gen() -> qm.IsEmptyCondition:
    return qm.IsEmptyCondition(is_empty=qm.PayloadField(key="gen"))


def _src(source: str) -> qm.FieldCondition:
    return qm.FieldCondition(key="source", match=qm.MatchValue(value=source))


_TOO_MANY = object()


def _read_pointers(client: Any, source: str | None) -> Any:
    """Instantánea de punteros: None sin colección de metadatos, `_TOO_MANY` si son
    demasiados para el filtro, o `{source: active_gen}` (del `source` pedido o de todos).
    """
    if not hasattr(client, "collection_exists"):
        return _TOO_MANY
    meta = f"{settings.qdrant_collection}_sources"
    if not client.collection_exists(meta):
        return None
    if source:
        return _active_generations(client, {source})
    records, _ = client.scroll(
        meta,
        scroll_filter=qm.Filter(must=[qm.FieldCondition(key="kind", match=qm.MatchValue(value="active"))]),
        limit=MAX_POINTERS_IN_FILTER + 1,
        with_payload=["source", "active_gen"],
    )
    if len(records) > MAX_POINTERS_IN_FILTER:
        return _TOO_MANY
    return {r.payload["source"]: r.payload.get("active_gen") for r in records if r.payload and r.payload.get("source")}


def _visibility_filter(pointers: Any, source: str | None) -> qm.Filter | None:
    """Regla de visibilidad dentro de la consulta vectorial (None si hay demasiados punteros).

    Visible: puntos del `active_gen` de su fichero, o puntos sin `gen` de ficheros
    sin puntero. Así las generaciones inactivas (p. ej. restos de una limpieza que
    falló) nunca ocupan resultados de la consulta.
    """
    if pointers is _TOO_MANY:
        return None
    pointers = pointers or {}
    if source:
        active = pointers.get(source)
        gen_rule = qm.FieldCondition(key="gen", match=qm.MatchValue(value=active)) if active else _no_gen()
        return qm.Filter(must=[_src(source), gen_rule])
    should: list[Any] = [
        qm.Filter(must=[_src(src), qm.FieldCondition(key="gen", match=qm.MatchValue(value=gen))])
        for src, gen in pointers.items()
        if gen
    ]
    legacy = qm.Filter(must=[_no_gen()])
    if pointers:
        legacy = qm.Filter(
            must=[_no_gen()],
            must_not=[qm.FieldCondition(key="source", match=qm.MatchAny(any=sorted(pointers)))],
        )
    should.append(legacy)
    return qm.Filter(should=should)


def _scan(
    client: Any, vector: list[float], source: str | None, pointers: Any, limit: int
) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
    """Consulta paginada con post-filtro.

    Devuelve los resultados y la instantánea de punteros de TODAS las fuentes
    examinadas (`None` = sin puntero), para poder comprobar después si cambió.
    """
    query_filter = _visibility_filter(pointers, source)
    if query_filter is None:
        # Demasiados punteros para el filtro: se excluyen en la consulta al menos
        # las generaciones en curso y el resto se filtra después (post-filtro).
        must = [_src(source)] if source else []
        pending = _pending_generations(client)
        must_not = [qm.FieldCondition(key="gen", match=qm.MatchAny(any=sorted(pending)))] if pending else None
        query_filter = qm.Filter(must=must or None, must_not=must_not) if (must or must_not) else None
    page_size = max(limit * 4, 50)
    active: dict[str, str] = {}
    snapshot: dict[str, str | None] = {}
    checked: set[str | None] = set()
    items: list[dict[str, Any]] = []
    offset = 0
    # Pagina filtrando sobre la marcha (defensa en profundidad) hasta reunir `limit`
    # resultados visibles o agotar los resultados; sin tope de resultados examinados.
    while len(items) < limit:
        options = {
            "collection_name": settings.qdrant_collection,
            "limit": page_size,
            "offset": offset,
            "query_filter": query_filter,
            "with_payload": True,
        }
        if hasattr(client, "query_points"):
            hits = client.query_points(query=vector, **options).points
        else:
            hits = client.search(query_vector=vector, **options)
        new_sources = {(h.payload or {}).get("source") for h in hits} - checked
        found = _active_generations(client, {x for x in new_sources if x})
        active.update(found)
        snapshot.update({x: found.get(x) for x in new_sources if x})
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
        if len(hits) < page_size:
            break
        offset += page_size
    return items, snapshot


def doc_search(query: str, k: int = 5, source: str | None = None) -> dict[str, Any]:
    vector = embedder().encode(query, normalize_embeddings=True).tolist()
    client = qdrant()
    limit = max(k * 3, k)
    items: list[dict[str, Any]] = []
    # Un puntero puede cambiar entre construir el filtro y consultar: si al terminar
    # los punteros implicados ya no coinciden, se reintenta (acotado); tras el último
    # intento se devuelven los resultados de ese intento (mejor esfuerzo).
    for _attempt in range(MAX_SEARCH_ATTEMPTS):
        pointers = _read_pointers(client, source)
        items, seen = _scan(client, vector, source, pointers, limit)
        if pointers is _TOO_MANY:
            # Todas las fuentes examinadas, también las que no tenían puntero (None):
            # si una fuente antigua confirma su primera generación, None→gen es cambio.
            now = _active_generations(client, set(seen))
            stable = all(now.get(src) == gen for src, gen in seen.items())
        else:
            stable = _read_pointers(client, source) == pointers
        if stable:
            break
    ce = reranker()
    if ce and len(items) > 1:
        scores = ce.predict([(query, it["text"]) for it in items])
        for it, score in zip(items, scores):
            it["score"] = float(score)
        items.sort(key=lambda x: x["score"], reverse=True)
    return {"items": items[:k]}
