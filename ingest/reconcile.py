"""Sustitución segura de los puntos de un fichero en Qdrant al reingerir.

Solo depende de qdrant-client para poder probarse sin la pila de embeddings.

Esquema de generaciones:

* Cada reingesta de un fichero (`source`) es una generación nueva: `gen` (uuid4)
  y `gen_ts` (instante de inicio). El orden total es (`gen_ts`, `gen`).
* Los puntos se escriben en streaming por lotes acotados con `gen`/`gen_ts`.
  La búsqueda (`app/mcp_tools.py`) solo devuelve puntos sin `gen` (anteriores a
  este esquema) o cuya generación tiene un registro confirmado, así que una
  generación sin confirmar nunca es visible.
* Registro durable por (source, gen) en la colección `<colección>_sources`
  (independiente de los puntos: existe aunque el fichero no genere fragmentos).
* Publicación: el único punto de confirmación es el `upsert` del registro con
  `complete: true` (con relectura si el error es ambiguo).
* Cualquier fallo antes de confirmar borra los puntos y el registro de la propia
  generación y relanza el error; la generación anterior queda intacta.
* Tras confirmar nunca se deshace: si ya hay una generación completa posterior,
  esta se retira; si no, borra las generaciones anteriores (puntos y registros) y
  los puntos antiguos sin `gen_ts`. Ambos pasos son de mejor esfuerzo: un fallo se
  registra y lo que quede lo limpia la siguiente ingesta.
"""
import logging
import os
import time
import uuid
from collections.abc import Iterable

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

BATCH_SIZE = 64
logger = logging.getLogger(__name__)

def point_id(chunk_id: str, gen: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk_id}#{gen}"))


def meta_collection(collection: str) -> str:
    return f"{collection}_sources"


def _record_id(source: str, gen: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"source-gen:{source}#{gen}"))


def _ensure_meta(qdrant: QdrantClient, collection: str) -> str:
    meta = meta_collection(collection)
    if not qdrant.collection_exists(meta):
        try:
            qdrant.create_collection(meta, vectors_config=qm.VectorParams(size=1, distance=qm.Distance.DOT))
        except Exception:
            # Carrera: otra ingesta concurrente la creó entre la comprobación y aquí.
            if not qdrant.collection_exists(meta):
                raise
    return meta


def _commit_state(qdrant: QdrantClient, meta: str, source: str, gen: str) -> bool | None:
    """Relee el registro tras un error al confirmar: True/False, o None si no se puede saber."""
    try:
        records = qdrant.retrieve(meta, ids=[_record_id(source, gen)], with_payload=True)
    except Exception:
        logger.warning("No se pudo releer el registro %s/%s", source, gen, exc_info=True)
        return None
    return bool(records) and (records[0].payload or {}).get("complete") is True


def _write_record(qdrant: QdrantClient, meta: str, source: str, gen: str, gen_ts: int, complete: bool) -> None:
    # upsert (no set_payload): recrea el registro si otra ejecución lo borró.
    qdrant.upsert(
        meta,
        points=[
            qm.PointStruct(
                id=_record_id(source, gen),
                vector=[1.0],
                payload={"source": source, "gen": gen, "gen_ts": gen_ts, "complete": complete},
            )
        ],
    )


def _src(source: str) -> qm.FieldCondition:
    return qm.FieldCondition(key="source", match=qm.MatchValue(value=source))


def _gen(gen: str) -> qm.FieldCondition:
    return qm.FieldCondition(key="gen", match=qm.MatchValue(value=gen))


def _rollback(qdrant: QdrantClient, collection: str, meta: str | None, source: str, gen: str) -> None:
    """Borra puntos y registro de la propia generación (mejor esfuerzo)."""
    try:
        qdrant.delete(collection, points_selector=qm.FilterSelector(filter=qm.Filter(must=[_src(source), _gen(gen)])))
        if meta is not None:
            qdrant.delete(meta, points_selector=qm.PointIdsList(points=[_record_id(source, gen)]))
    except Exception:  # no debe ocultar el error original
        logger.warning("No se pudo deshacer la generación %s de %s", gen, source, exc_info=True)


def _records_with_ts(qdrant: QdrantClient, meta: str, source: str, gen_ts: int, *, complete_only: bool) -> set[str]:
    must = [_src(source), qm.FieldCondition(key="gen_ts", range=qm.Range(gte=gen_ts, lte=gen_ts))]
    if complete_only:
        must.append(qm.FieldCondition(key="complete", match=qm.MatchValue(value=True)))
    gens: set[str] = set()
    offset = None
    while True:
        records, offset = qdrant.scroll(
            meta, scroll_filter=qm.Filter(must=must), limit=256, offset=offset, with_payload=["gen"]
        )
        gens.update(str((r.payload or {}).get("gen")) for r in records)
        if offset is None:
            return gens


def _newer_complete_exists(qdrant: QdrantClient, meta: str, source: str, gen_ts: int, gen: str) -> bool:
    """¿Hay una generación completa posterior en el orden total (gen_ts, gen)?"""
    newer = qdrant.count(
        meta,
        count_filter=qm.Filter(
            must=[
                _src(source),
                qm.FieldCondition(key="gen_ts", range=qm.Range(gt=gen_ts)),
                qm.FieldCondition(key="complete", match=qm.MatchValue(value=True)),
            ]
        ),
        exact=True,
    ).count
    if newer:
        return True
    return any(g > gen for g in _records_with_ts(qdrant, meta, source, gen_ts, complete_only=True))


def _delete_older(qdrant: QdrantClient, collection: str, meta: str, source: str, gen_ts: int, gen: str) -> None:
    """Borra puntos y registros anteriores en el orden (gen_ts, gen), completos o no."""
    older = qm.Filter(
        must=[_src(source)],
        should=[
            qm.FieldCondition(key="gen_ts", range=qm.Range(lt=gen_ts)),
            qm.IsEmptyCondition(is_empty=qm.PayloadField(key="gen_ts")),
        ],
    )
    older_ties = sorted(g for g in _records_with_ts(qdrant, meta, source, gen_ts, complete_only=False) if g < gen)
    for target in (collection, meta):
        qdrant.delete(target, points_selector=qm.FilterSelector(filter=older))
        if older_ties:
            qdrant.delete(
                target,
                points_selector=qm.FilterSelector(
                    filter=qm.Filter(must=[_src(source), qm.FieldCondition(key="gen", match=qm.MatchAny(any=older_ties))])
                ),
            )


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
    Devuelve los puntos publicados (0 si una generación completa posterior la
    sustituyó). Una generación posterior aún en curso no hace retirarse a esta:
    cuando se publique, será ella quien borre a esta.
    """
    gen = uuid.uuid4().hex
    # Microsegundos: cabe exacto en un float64 (los Range de Qdrant son float).
    gen_ts = time.time_ns() // 1000 if gen_ts is None else gen_ts
    meta: str | None = None
    count = 0
    try:
        meta = _ensure_meta(qdrant, collection)
        _write_record(qdrant, meta, source, gen, gen_ts, complete=False)
        batch: list[qm.PointStruct] = []
        for cid, vector, payload in items:
            batch.append(
                qm.PointStruct(
                    id=point_id(cid, gen),
                    vector=vector,
                    payload={**payload, "gen": gen, "gen_ts": gen_ts},
                )
            )
            count += 1
            if len(batch) >= batch_size:
                qdrant.upsert(collection, points=batch)
                batch = []
        if batch:
            qdrant.upsert(collection, points=batch)
    except BaseException:
        # Antes de confirmar: se deshace la propia generación y se relanza.
        _rollback(qdrant, collection, meta, source, gen)
        raise
    try:
        _write_record(qdrant, meta, source, gen, gen_ts, complete=True)
    except BaseException as exc:
        # El upsert pudo aplicarse aunque la respuesta fallara: se relee el registro.
        state = _commit_state(qdrant, meta, source, gen)
        if state is False:
            _rollback(qdrant, collection, meta, source, gen)
            raise
        if state is None:
            # Estado desconocido: se prefiere conservar a perder datos. Los puntos se
            # quedan pero, sin registro confirmado, la búsqueda no los muestra y la
            # próxima ingesta los retirará.
            logger.warning(
                "No se pudo confirmar ni verificar la generación %s de %s; se conservan sus puntos",
                gen,
                source,
                exc_info=True,
            )
            raise
        logger.warning("El registro de %s/%s se aplicó pese al error; se da por confirmado", source, gen)
        if not isinstance(exc, Exception):
            # KeyboardInterrupt/SystemExit: la generación queda confirmada, pero la
            # interrupción se propaga siempre (sin limpieza; la hará la próxima ingesta).
            raise
    # Tras la confirmación nunca se deshace: retirarse (si hay una generación
    # completa posterior) y borrar las anteriores es de mejor esfuerzo. Lo que
    # quede lo limpiará `_delete_older` en la siguiente ejecución.
    try:
        if _newer_complete_exists(qdrant, meta, source, gen_ts, gen):
            logger.info("Generación %s de %s sustituida por una generación completa posterior; se retira", gen, source)
            _rollback(qdrant, collection, meta, source, gen)
            return 0
        _delete_older(qdrant, collection, meta, source, gen_ts, gen)
    except Exception:
        logger.warning(
            "Generación %s de %s publicada, pero la limpieza posterior falló; se completará en la próxima ingesta",
            gen,
            source,
            exc_info=True,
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
    """Borra puntos del esquema antiguo. Llamar solo tras una ingesta completa correcta.

    Solo toca puntos SIN `gen` (anteriores al esquema de generaciones): un punto con
    `gen` lo escribió este esquema con su `source` real (p. ej. un `a.md` de primer
    nivel ingerido antes) y nunca se clasifica como antiguo por la entrada actual.
    """
    legacy = legacy_sources(sources)
    if not legacy:
        return
    qdrant.delete(
        collection,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(
                must=[
                    qm.FieldCondition(key="source", match=qm.MatchAny(any=legacy)),
                    qm.IsEmptyCondition(is_empty=qm.PayloadField(key="gen")),
                ]
            )
        ),
    )


def migrate_legacy_enabled(flag: bool = False, env: dict | None = None) -> bool:
    """La purga de nombres base antiguos es opcional: `--migrate-legacy` o `MIGRATE_LEGACY=1`."""
    value = (os.environ if env is None else env).get("MIGRATE_LEGACY", "")
    return flag or value.strip().lower() in {"1", "true", "yes"}


def finalize_ingest(qdrant: QdrantClient, collection: str, sources: list[str], *, migrate_legacy: bool = False) -> None:
    """Pasos tras ingerir todos los ficheros sin errores.

    La purga de `purge_legacy` infiere los restos antiguos a partir de la entrada
    actual, lo que es ambiguo (un `a.md` de primer nivel ingerido antes desde otra
    raíz parecería un resto). Por eso solo se ejecuta si se pide explícitamente, en
    la primera ingesta tras actualizar y con la raíz de entrada original completa.
    """
    if migrate_legacy:
        purge_legacy(qdrant, collection, sources)


def reset_collection(qdrant: QdrantClient, collection: str) -> None:
    """Borra la colección de documentos y la de registros de generación."""
    for name in (collection, meta_collection(collection)):
        if qdrant.collection_exists(name):
            qdrant.delete_collection(name)
