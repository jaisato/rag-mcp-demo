"""Sustitución segura de los puntos de un fichero en Qdrant al reingerir.

Solo depende de qdrant-client para poder probarse sin la pila de embeddings.

Esquema de generaciones con puntero activo por fichero (`source`):

* Cada reingesta de un fichero es una generación nueva (`gen`, uuid4). Antes de
  escribir ningún punto se registra un marcador *pendiente* en la colección de
  metadatos `<colección>_sources`; los puntos se escriben en streaming por lotes
  acotados con `gen` en el payload.
* Confirmar = un único `upsert` del *puntero activo* del fichero (id
  determinista a partir de `source`) con `active_gen = gen`: sobrescritura
  atómica. Semántica: gana la última confirmación; no depende de relojes.
* La búsqueda (`app/mcp_tools.py`) excluye en la consulta los `gen` pendientes y
  después solo muestra, por fichero, los puntos de `active_gen` (o los puntos
  antiguos sin `gen` si el fichero aún no tiene puntero): nunca hay dos
  generaciones visibles a la vez.
* Un fallo antes de confirmar borra los puntos y el marcador propios y relanza.
  Si la confirmación da un error ambiguo, se relee el puntero para decidir.
* Tras confirmar, limpieza de mejor esfuerzo: se retira el marcador propio y se
  borran los puntos del fichero cuyo `gen` no es el activo ni está pendiente.
  Un fallo se registra; la siguiente ingesta limpia lo que quede.
"""
import logging
import os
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


def active_pointer_id(source: str) -> str:
    """Id del puntero activo del fichero; debe coincidir con `app/mcp_tools.py`."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"active:{source}"))


def _pending_id(source: str, gen: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"pending:{source}#{gen}"))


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


def _src(source: str) -> qm.FieldCondition:
    return qm.FieldCondition(key="source", match=qm.MatchValue(value=source))


def _gen(gen: str) -> qm.FieldCondition:
    return qm.FieldCondition(key="gen", match=qm.MatchValue(value=gen))


def _active_gen(qdrant: QdrantClient, meta: str, source: str) -> str | None:
    records = qdrant.retrieve(meta, ids=[active_pointer_id(source)], with_payload=True)
    return (records[0].payload or {}).get("active_gen") if records else None


def _pending_gens(qdrant: QdrantClient, meta: str, source: str) -> set[str]:
    must = [_src(source), qm.FieldCondition(key="kind", match=qm.MatchValue(value="pending"))]
    gens: set[str] = set()
    offset = None
    while True:
        records, offset = qdrant.scroll(
            meta, scroll_filter=qm.Filter(must=must), limit=256, offset=offset, with_payload=["gen"]
        )
        gens.update(str((r.payload or {}).get("gen")) for r in records)
        if offset is None:
            return gens


def _drop_pending(qdrant: QdrantClient, meta: str, source: str, gen: str) -> None:
    qdrant.delete(meta, points_selector=qm.PointIdsList(points=[_pending_id(source, gen)]))


def _rollback(qdrant: QdrantClient, collection: str, meta: str | None, source: str, gen: str) -> None:
    """Borra puntos y marcador pendiente de la propia generación (mejor esfuerzo)."""
    try:
        qdrant.delete(collection, points_selector=qm.FilterSelector(filter=qm.Filter(must=[_src(source), _gen(gen)])))
        if meta is not None:
            _drop_pending(qdrant, meta, source, gen)
    except Exception:  # no debe ocultar el error original
        logger.warning("No se pudo deshacer la generación %s de %s", gen, source, exc_info=True)


def _commit_state(qdrant: QdrantClient, meta: str, source: str, gen: str) -> bool | None:
    """Tras un error al confirmar: ¿apunta el puntero a `gen`? None si no se puede saber."""
    try:
        return _active_gen(qdrant, meta, source) == gen
    except Exception:
        logger.warning("No se pudo releer el puntero activo de %s", source, exc_info=True)
        return None


def _cleanup(qdrant: QdrantClient, collection: str, meta: str, source: str, gen: str) -> None:
    """Retira el marcador propio y los puntos que no son del `gen` activo ni pendientes."""
    _drop_pending(qdrant, meta, source, gen)
    active = _active_gen(qdrant, meta, source)
    if active is None:
        return
    keep = sorted({active} | _pending_gens(qdrant, meta, source))
    qdrant.delete(
        collection,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(
                must=[_src(source)],
                # Incluye puntos sin `gen` (antiguos): ya no son visibles al existir puntero.
                must_not=[qm.FieldCondition(key="gen", match=qm.MatchAny(any=keep))],
            )
        ),
    )


def replace_source(
    qdrant: QdrantClient,
    collection: str,
    source: str,
    items: Iterable[tuple[str, list[float], dict]],
    *,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Sustituye los puntos de `source` por los `(chunk_id, vector, payload)` de `items`.

    `items` puede ser un generador que calcula los embeddings bajo demanda.
    Devuelve el número de puntos de la generación confirmada.
    """
    gen = uuid.uuid4().hex
    meta: str | None = None
    count = 0
    try:
        meta = _ensure_meta(qdrant, collection)
        # Marcador pendiente ANTES de cualquier punto: la búsqueda los excluye y la
        # limpieza de otras ejecuciones no los toca.
        qdrant.upsert(
            meta,
            points=[
                qm.PointStruct(
                    id=_pending_id(source, gen), vector=[1.0], payload={"kind": "pending", "source": source, "gen": gen}
                )
            ],
        )
        batch: list[qm.PointStruct] = []
        for cid, vector, payload in items:
            batch.append(qm.PointStruct(id=point_id(cid, gen), vector=vector, payload={**payload, "gen": gen}))
            count += 1
            if len(batch) >= batch_size:
                qdrant.upsert(collection, points=batch)
                batch = []
        if batch:
            qdrant.upsert(collection, points=batch)
        # Una limpieza concurrente pudo borrar puntos propios en una carrera muy
        # estrecha: antes de confirmar se verifica que la generación está entera.
        written = qdrant.count(collection, count_filter=qm.Filter(must=[_src(source), _gen(gen)]), exact=True).count
        if written != count:
            raise RuntimeError(f"Generación {gen} de {source} incompleta ({written}/{count}); no se confirma")
    except BaseException:
        _rollback(qdrant, collection, meta, source, gen)
        raise
    # Confirmación: sobrescritura atómica del puntero activo.
    try:
        qdrant.upsert(
            meta,
            points=[
                qm.PointStruct(
                    id=active_pointer_id(source),
                    vector=[1.0],
                    payload={"kind": "active", "source": source, "active_gen": gen},
                )
            ],
        )
    except BaseException as exc:
        # El upsert pudo aplicarse aunque la respuesta fallara: se relee el puntero.
        state = _commit_state(qdrant, meta, source, gen)
        if state is False:
            _rollback(qdrant, collection, meta, source, gen)
            raise
        if state is None:
            # Estado desconocido: se conservan los puntos (invisibles salvo que el
            # puntero apunte a ellos); la próxima ingesta los retirará.
            logger.warning("No se pudo confirmar ni verificar la generación %s de %s", gen, source, exc_info=True)
            raise
        logger.warning("El puntero de %s se actualizó pese al error; se da por confirmado", source)
        if not isinstance(exc, Exception):
            raise  # KeyboardInterrupt/SystemExit: confirmada, pero se propaga siempre
    try:
        _cleanup(qdrant, collection, meta, source, gen)
    except Exception:
        logger.warning("Generación %s de %s confirmada; la limpieza falló y se completará después", gen, source, exc_info=True)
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
