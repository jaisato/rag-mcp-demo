"""Limpieza de puntos obsoletos antes de reingerir ficheros en Qdrant.

Solo depende de qdrant-client para poder probarse sin la pila de embeddings.
"""
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


def _delete_sources(qdrant: QdrantClient, collection: str, sources: list[str]) -> None:
    if not sources:
        return
    qdrant.delete(
        collection,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(must=[qm.FieldCondition(key="source", match=qm.MatchAny(any=sorted(sources)))])
        ),
    )


def legacy_sources(sources: list[str]) -> list[str]:
    """Nombres base que usaba el esquema antiguo (id/source = path.name) para ficheros en subcarpetas.

    Solo se devuelven los que no coinciden con un fichero de primer nivel: un
    `source` sin `/` que no es un fichero de la raíz solo puede ser un resto del
    esquema antiguo. Si existe un fichero de primer nivel con ese nombre, sus
    puntos se reconcilian con `purge_file`, que borra por su propio `source`.
    """
    top_level = {s for s in sources if "/" not in s}
    return sorted({s.rsplit("/", 1)[-1] for s in sources if "/" in s} - top_level)


def purge_legacy(qdrant: QdrantClient, collection: str, sources: list[str]) -> None:
    """Borra puntos creados con el esquema antiguo basado en el nombre base."""
    _delete_sources(qdrant, collection, legacy_sources(sources))


def purge_file(qdrant: QdrantClient, collection: str, source: str) -> None:
    """Borra los puntos existentes de `source` antes de volver a insertarlo.

    Así un fichero que ahora genera menos fragmentos o páginas no deja puntos
    de índice superior huérfanos.
    """
    _delete_sources(qdrant, collection, [source])
