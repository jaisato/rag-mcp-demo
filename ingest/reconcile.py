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
    compartido) se ordenan por (`gen_ts`, `gen`): `gen_ts` es el instante de inicio y
    `gen` desempata. Al terminar, la generación se marca `complete`; si ya existe una
    generación completa posterior, esta se retira; si no, borra todas las anteriores
    (completas o no). Una generación posterior aún en curso no hace retirarse a
    esta: cuando termine, será ella quien borre a esta.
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
    # Marca la generación como completa: solo una generación completa puede
    # sustituir a otra (una más nueva aún en curso podría fallar).
    qdrant.set_payload(collection, payload={"complete": True}, points=_own_generation(source, gen))
    if _newer_complete_exists(qdrant, collection, source, gen_ts, gen):
        logger.info("Generación %s de %s sustituida por una generación completa más reciente; se retira", gen, source)
        _delete_own_generation(qdrant, collection, source, gen)
        return 0
    # Retira todo lo anterior en el orden (gen_ts, gen), completo o no, y los puntos
    # sin gen_ts (anteriores a este esquema). Nunca toca generaciones posteriores.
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
    older_ties = sorted(g for g in _gens_with_ts(qdrant, collection, source, gen_ts) if g < gen)
    if older_ties:
        qdrant.delete(
            collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[source_cond, qm.FieldCondition(key="gen", match=qm.MatchAny(any=older_ties))])
            ),
        )
    return count


def _gens_with_ts(
    qdrant: QdrantClient, collection: str, source: str, gen_ts: int, *, complete_only: bool = False
) -> set[str]:
    """Generaciones de `source` con exactamente este `gen_ts` (desempate por `gen`)."""
    must = [
        qm.FieldCondition(key="source", match=qm.MatchValue(value=source)),
        qm.FieldCondition(key="gen_ts", range=qm.Range(gte=gen_ts, lte=gen_ts)),
    ]
    if complete_only:
        must.append(qm.FieldCondition(key="complete", match=qm.MatchValue(value=True)))
    gens: set[str] = set()
    offset = None
    while True:
        records, offset = qdrant.scroll(
            collection, scroll_filter=qm.Filter(must=must), limit=256, offset=offset, with_payload=["gen"]
        )
        gens.update(str((r.payload or {}).get("gen")) for r in records)
        if offset is None:
            return gens


def _newer_complete_exists(qdrant: QdrantClient, collection: str, source: str, gen_ts: int, gen: str) -> bool:
    """¿Hay una generación completa posterior en el orden total (gen_ts, gen)?"""
    newer = qdrant.count(
        collection,
        count_filter=qm.Filter(
            must=[
                qm.FieldCondition(key="source", match=qm.MatchValue(value=source)),
                qm.FieldCondition(key="gen_ts", range=qm.Range(gt=gen_ts)),
                qm.FieldCondition(key="complete", match=qm.MatchValue(value=True)),
            ]
        ),
        exact=True,
    ).count
    if newer:
        return True
    return any(g > gen for g in _gens_with_ts(qdrant, collection, source, gen_ts, complete_only=True))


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
