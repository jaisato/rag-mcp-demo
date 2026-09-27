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

    `items` puede ser un generador que calcula los embeddings: si lanza, la
    excepción se propaga antes de borrar nada.
    """
    batch: list[qm.PointStruct] = []
    ids: list[str] = []
    for cid, vector, payload in items:
        pid = point_id(cid)
        ids.append(pid)
        batch.append(qm.PointStruct(id=pid, vector=vector, payload=payload))
        if len(batch) >= BATCH_SIZE:
            qdrant.upsert(collection, points=batch)
            batch = []
    if batch:
        qdrant.upsert(collection, points=batch)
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
