"""Sustitución segura de los puntos de un fichero en Qdrant al reingerir.

Solo depende de qdrant-client para poder probarse sin la pila de embeddings.
Orden deliberado: primero se insertan los puntos nuevos y solo después se borran
los obsoletos; si la extracción o el embedding fallan a mitad, los puntos que
ya eran buscables siguen ahí.
"""
import uuid
from collections.abc import Iterable

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

BATCH_SIZE = 64


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def replace_source(
    qdrant: QdrantClient,
    collection: str,
    source: str,
    items: Iterable[tuple[str, list[float], dict]],
) -> int:
    """Upsert de los `(chunk_id, vector, payload)` de `source` y borrado de sus puntos obsoletos.

    `items` puede ser un generador que calcula los embeddings: se consume
    entero antes de escribir, así que si lanza la colección queda intacta.
    """
    # Se materializan TODOS los puntos del fichero (extracción + embeddings)
    # antes de la primera escritura: si algo falla a mitad, la colección no
    # cambia (antes un lote ya escrito dejaba el documento mezclado).
    points = [qm.PointStruct(id=point_id(cid), vector=vector, payload=payload) for cid, vector, payload in items]
    ids = [p.id for p in points]
    for start in range(0, len(points), BATCH_SIZE):
        qdrant.upsert(collection, points=points[start : start + BATCH_SIZE])
    # Fragmentos que el fichero ya no genera (acortado) o con otro id.
    qdrant.delete(
        collection,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(
                must=[qm.FieldCondition(key="source", match=qm.MatchValue(value=source))],
                must_not=[qm.HasIdCondition(has_id=ids)],
            )
        ),
    )
    return len(ids)


def legacy_sources(sources: list[str]) -> list[str]:
    """Nombres base que usaba el esquema antiguo (id/source = path.name) para ficheros en subcarpetas.

    Solo se devuelven los que no coinciden con un fichero de primer nivel: un
    `source` sin `/` que no es un fichero de la raíz solo puede ser un resto del
    esquema antiguo. Si existe un fichero de primer nivel con ese nombre, sus
    puntos se reconcilian con `replace_source`, que borra por su propio `source`.
    """
    top_level = {s for s in sources if "/" not in s}
    return sorted({s.rsplit("/", 1)[-1] for s in sources if "/" in s} - top_level)


def purge_legacy(qdrant: QdrantClient, collection: str, sources: list[str]) -> None:
    """Borra puntos del esquema antiguo. Llamar solo tras una ingesta completa correcta."""
    legacy = legacy_sources(sources)
    if not legacy:
        return
    qdrant.delete(
        collection,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(must=[qm.FieldCondition(key="source", match=qm.MatchAny(any=legacy))])
        ),
    )
