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
* Una generación vacía (el fichero no produce ningún fragmento, p. ej. un PDF
  escaneado reingerido sin `--ocr`) no se publica salvo `allow_empty=True`:
  publicarla retiraría el contenido visible del fichero. Se omite con un aviso.
* Un fallo antes de intentar confirmar borra los puntos y el marcador propios y
  relanza. Si la confirmación da error, se relee el puntero; si no apunta a esta
  generación, sus puntos se conservan como restos invisibles (una escritura
  retrasada podría aplicarse después).
* Tras una confirmación verificada, limpieza de mejor esfuerzo: se retira el
  marcador propio y solo la generación que estaba activa al empezar (P0) y los
  puntos sin `gen`; ver `_cleanup` para por qué es seguro. Un fallo se registra.
"""
import logging
import os
import uuid
from collections.abc import Iterable
from itertools import chain
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

BATCH_SIZE = 64
#: Campos de payload con índice `keyword`: los usan los filtros de la ingesta
#: (`source`/`gen` al contar y limpiar) y de la búsqueda (`kind` en los metadatos).
POINT_INDEXES = ("source", "gen")
META_INDEXES = ("kind",)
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


def ensure_indexes(qdrant: QdrantClient, collection: str) -> None:
    """Crea los índices `keyword` de la colección de puntos y de la de metadatos.

    Idempotente: Qdrant acepta volver a crear un índice igual, así que sirve
    también para índices ya existentes o para colecciones de versiones anteriores.
    Un fallo solo se registra: los filtros funcionan sin índice, solo más despacio.
    """
    meta = _ensure_meta(qdrant, collection)
    for name, fields in ((collection, POINT_INDEXES), (meta, META_INDEXES)):
        for field in fields:
            try:
                qdrant.create_payload_index(name, field_name=field, field_schema=qm.PayloadSchemaType.KEYWORD)
            except Exception:
                logger.warning("No se pudo crear el índice keyword %s.%s", name, field, exc_info=True)


def _src(source: str) -> qm.FieldCondition:
    return qm.FieldCondition(key="source", match=qm.MatchValue(value=source))


def _gen(gen: str) -> qm.FieldCondition:
    return qm.FieldCondition(key="gen", match=qm.MatchValue(value=gen))


def _no_gen() -> qm.IsEmptyCondition:
    return qm.IsEmptyCondition(is_empty=qm.PayloadField(key="gen"))


def _active_gen(qdrant: QdrantClient, meta: str, source: str) -> str | None:
    records = qdrant.retrieve(meta, ids=[active_pointer_id(source)], with_payload=True)
    return (records[0].payload or {}).get("active_gen") if records else None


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


def _cleanup(qdrant: QdrantClient, collection: str, meta: str, source: str, gen: str, previous: str | None) -> None:
    """Tras una confirmación verificada: retira el marcador propio y la generación `previous`.

    `previous` (P0) es el `active_gen` que había ANTES de que esta ejecución
    escribiera su marcador. Por qué borrar solo P0 es seguro sin relojes ni CAS:

    * P0 ya estaba confirmada cuando empezó esta ejecución.
    * Cada generación la confirma una única ejecución, una sola vez.
    * Tras nuestra confirmación el puntero vale nuestro `gen` o el de una
      confirmación posterior; nunca puede volver a P0.

    Luego borrar P0 nunca retira la generación activa, ni la de otra ejecución en
    curso (que aún no está confirmada, así que no puede ser P0). Los puntos sin
    `gen` (anteriores al esquema) también son seguros de borrar: dejan de ser
    visibles en cuanto existe un puntero. Generaciones sustituidas que esta
    ejecución no llegó a observar, o las de ejecuciones que murieron, quedan como
    restos invisibles hasta `--reset`.
    """
    _drop_pending(qdrant, meta, source, gen)
    stale: list[Any] = [_no_gen()]
    if previous and previous != gen:
        stale.append(_gen(previous))
    qdrant.delete(
        collection,
        points_selector=qm.FilterSelector(filter=qm.Filter(must=[_src(source)], should=stale)),
    )


def _skip_empty(qdrant: QdrantClient, collection: str, source: str, previous: str | None) -> None:
    """Aviso al omitir una generación vacía, con los puntos visibles que conserva el fichero."""
    visible = qm.Filter(must=[_src(source), _gen(previous) if previous else _no_gen()])
    kept = qdrant.count(collection, count_filter=visible, exact=True).count
    logger.warning(
        "%s no produjo ningún fragmento (¿PDF escaneado sin --ocr?): no se publica la generación "
        "vacía y se conservan sus %d puntos visibles. Con --allow-empty se publicaría y el fichero "
        "desaparecería de las búsquedas; --reset recrea el índice desde cero.",
        source,
        kept,
    )


_END = object()


def replace_source(
    qdrant: QdrantClient,
    collection: str,
    source: str,
    items: Iterable[tuple[str, list[float], dict]],
    *,
    batch_size: int = BATCH_SIZE,
    allow_empty: bool = False,
) -> int:
    """Sustituye los puntos de `source` por los `(chunk_id, vector, payload)` de `items`.

    `items` puede ser un generador que calcula los embeddings bajo demanda.
    Devuelve el número de puntos de la generación confirmada.

    Si `items` no produce nada, la generación vacía solo se publica con
    `allow_empty=True` (retira el contenido visible del fichero); si no, se omite
    el fichero con un aviso, sin escribir nada en Qdrant, y se devuelve 0.
    """
    gen = uuid.uuid4().hex
    meta: str | None = None
    previous: str | None = None
    count = 0
    try:
        meta = _ensure_meta(qdrant, collection)
        # P0: generación activa antes de empezar; la única que la limpieza borrará.
        previous = _active_gen(qdrant, meta, source)
        # Se mira el primer elemento antes de escribir nada: una generación vacía no
        # debe dejar ni marcador ni puntero.
        pending_items = iter(items)
        first = next(pending_items, _END)
        if first is _END and not allow_empty:
            _skip_empty(qdrant, collection, source, previous)
            return 0
        if first is not _END:
            pending_items = chain((first,), pending_items)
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
        for cid, vector, payload in pending_items:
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
        if state is not True:
            # No confirmada (o no verificable). No se borran los puntos propios: una
            # escritura retrasada del puntero podría aplicarse más tarde y dejaría el
            # fichero apuntando a una generación vacía. Se quedan como restos
            # invisibles (salvo que el puntero acabe apuntando a ellos) y tampoco se
            # toca P0. Solo se retira el marcador pendiente (mejor esfuerzo).
            logger.warning("No se pudo confirmar la generación %s de %s", gen, source, exc_info=True)
            try:
                _drop_pending(qdrant, meta, source, gen)
            except Exception:
                logger.warning("No se pudo retirar el marcador de %s/%s", source, gen, exc_info=True)
            raise
        logger.warning("El puntero de %s se actualizó pese al error; se da por confirmado", source)
        if not isinstance(exc, Exception):
            raise  # KeyboardInterrupt/SystemExit: confirmada, pero se propaga siempre
    try:
        _cleanup(qdrant, collection, meta, source, gen, previous)
    except Exception:
        # Ninguna ingesta posterior repite esta limpieza: lo que no se borró ahora
        # queda como resto invisible hasta `--reset`.
        logger.warning(
            "Generación %s de %s confirmada; la limpieza falló: la generación anterior y el marcador "
            "pendiente quedan como restos invisibles hasta --reset",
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
