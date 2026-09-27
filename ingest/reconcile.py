"""Sustitución segura de los puntos de un fichero en Qdrant al reingerir.

Solo depende de qdrant-client para poder probarse sin la pila de embeddings.

Esquema de generaciones: cada reingesta de un fichero usa una generación nueva
(`gen`, uuid4) que forma parte del id y del payload. Los puntos se escriben en
streaming por lotes acotados (memoria constante). Solo si todo el fichero se
procesó sin errores se borran las generaciones anteriores; si algo falla, se
borra la generación nueva y la anterior queda intacta. Mientras dura la ingesta
de un fichero, las búsquedas pueden ver brevemente ambas generaciones. Las
ejecuciones concurrentes se ordenan por `gen_ts` (ver `replace_source`).
"""
import logging
import time
import uuid
from collections.abc import Iterable

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

BATCH_SIZE = 64
logger = logging.getLogger(__name__)


def point_id(chunk_id: str, gen: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk_id}#{gen}"))


def _own_generation(source: str, gen: str) -> qm.FilterSelector:
    return qm.FilterSelector(
        filter=qm.Filter(
            must=[
                qm.FieldCondition(key="source", match=qm.MatchValue(value=source)),
                qm.FieldCondition(key="gen", match=qm.MatchValue(value=gen)),
            ]
        )
    )


def _delete_own_generation(qdrant: QdrantClient, collection: str, source: str, gen: str) -> None:
    try:
        qdrant.delete(collection, points_selector=_own_generation(source, gen))
    except Exception:  # no debe ocultar el error original
        logger.warning("No se pudo deshacer la generación %s de %s", gen, source, exc_info=True)


def replace_source(
    qdrant: QdrantClient,
    collection: str,
    source: str,
    items: Iterable[tuple[str, list[float], dict]],
    *,
    batch_size: int = BATCH_SIZE,
    gen_ts: int | None = None,
) -> int:
    """Sustituye los puntos de `source` por los `(chunk_id, vector, payload)` de `items`.

    `items` puede ser un generador que calcula los embeddings bajo demanda.
    Devuelve los puntos publicados (0 si otra ejecución más reciente la sustituyó).

    Ejecuciones concurrentes del mismo `source` (contenedores distintos, sin cerrojo
    compartido) se ordenan por `gen_ts` (instante de inicio): al terminar, una
    ejecución solo borra generaciones más antiguas que la suya y, si ya existe una
    más reciente, se retira ella misma. Nunca borra generaciones más nuevas.
    """
    gen = uuid.uuid4().hex
    # Microsegundos: cabe exacto en un float64 (los Range de Qdrant son float).
    gen_ts = time.time_ns() // 1000 if gen_ts is None else gen_ts
    source_cond = qm.FieldCondition(key="source", match=qm.MatchValue(value=source))
    batch: list[qm.PointStruct] = []
    count = 0
    try:
        for cid, vector, payload in items:
            batch.append(
                qm.PointStruct(
                    id=point_id(cid, gen), vector=vector, payload={**payload, "gen": gen, "gen_ts": gen_ts}
                )
            )
            count += 1
            if len(batch) >= batch_size:
                qdrant.upsert(collection, points=batch)
                batch = []
        if batch:
            qdrant.upsert(collection, points=batch)
    except BaseException:
        # Deshace la generación a medias (mejor esfuerzo); la anterior sigue intacta.
        _delete_own_generation(qdrant, collection, source, gen)
        raise
    newer = qdrant.count(
        collection,
        count_filter=qm.Filter(must=[source_cond, qm.FieldCondition(key="gen_ts", range=qm.Range(gt=gen_ts))]),
        exact=True,
    ).count
    if newer:
        logger.info("Generación %s de %s sustituida por una ejecución más reciente; se retira", gen, source)
        _delete_own_generation(qdrant, collection, source, gen)
        return 0
    # Éxito: retira solo generaciones más antiguas (y puntos sin gen_ts, anteriores
    # a este esquema), incluido lo que el fichero ya no genera.
    qdrant.delete(
        collection,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(
                must=[source_cond],
                should=[
                    qm.FieldCondition(key="gen_ts", range=qm.Range(lt=gen_ts)),
                    qm.IsEmptyCondition(is_empty=qm.PayloadField(key="gen_ts")),
                ],
            )
        ),
    )
    return count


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
