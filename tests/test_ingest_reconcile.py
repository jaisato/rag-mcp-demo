import logging
import sys
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
from reconcile import (
    active_pointer_id,
    legacy_sources,
    meta_collection,
    purge_legacy,
    replace_source,
)


def _client_with(points):
    c = QdrantClient(":memory:")
    c.create_collection("docs", vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
    c.upsert("docs", points=[
        qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)), vector=[0.1, 0.2], payload={"source": src, "chunk_id": cid})
        for src, cid in points
    ])
    return c


def _chunk_ids(c):
    pts, _ = c.scroll("docs", limit=100, with_payload=True)
    return sorted(p.payload["chunk_id"] for p in pts)


def _items(source, n):
    for i in range(n):
        cid = f"{source}:1:{i}"
        yield cid, [0.1, 0.2], {"source": source, "chunk_id": cid}


def test_legacy_basename_points_are_removed_on_upgrade():
    c = _client_with([("a.md", "a.md:1:0"), ("b.md", "b.md:1:0"), ("top.md", "top.md:1:0")])
    purge_legacy(c, "docs", ["x/a.md", "y/b.md", "top.md"])
    assert _chunk_ids(c) == ["top.md:1:0"]


def test_top_level_namesake_is_not_treated_as_legacy():
    assert legacy_sources(["a.md", "x/a.md", "y/b.md"]) == ["b.md"]


def _meta(c):
    pts, _ = c.scroll(meta_collection("docs"), limit=100, with_payload=True)
    return [p.payload for p in pts]


def _active(c, source):
    recs = c.retrieve(meta_collection("docs"), ids=[active_pointer_id(source)], with_payload=True)
    return recs[0].payload["active_gen"] if recs else None


def _pending(c):
    return [m for m in _meta(c) if m["kind"] == "pending"]


def _payloads(c):
    pts, _ = c.scroll("docs", limit=500, with_payload=True)
    return [p.payload for p in pts]


def test_success_leaves_only_the_new_generation():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(10)] + [("y/a.md", "y/a.md:1:0")])
    assert replace_source(c, "docs", "x/a.md", _items("x/a.md", 70)) == 70
    xs = [p for p in _payloads(c) if p["source"] == "x/a.md"]
    assert len(xs) == 70
    assert {p["gen"] for p in xs} == {_active(c, "x/a.md")}
    assert sum(p["source"] == "y/a.md" for p in _payloads(c)) == 1
    assert _pending(c) == []


def test_failure_after_first_batch_keeps_old_generation_and_no_leftovers():
    old = [("x/a.md", f"x/a.md:1:{i}") for i in range(70)]
    c = _client_with(old)

    def failing():
        for i in range(100):
            if i == 80:
                raise RuntimeError("embedding failed")
            cid = f"x/a.md:1:{i}"
            yield cid, [0.9, 0.1], {"source": "x/a.md", "chunk_id": cid}

    with pytest.raises(RuntimeError):
        replace_source(c, "docs", "x/a.md", failing())
    payloads = _payloads(c)
    assert len(payloads) == 70
    assert all("gen" not in p for p in payloads)
    assert _pending(c) == [] and _active(c, "x/a.md") is None


def _items_then(source, n, *, at, action, text=""):
    for i in range(n):
        if i == at:
            action()
        cid = f"{source}:1:{i}"
        yield cid, [0.1, 0.2], {"source": source, "chunk_id": cid, "text": text}


def _only_active(c, source, n):
    """La generación activa tiene `n` puntos; devuelve sus payloads."""
    active = _active(c, source)
    payloads = [p for p in _payloads(c) if p["source"] == source and p.get("gen") == active]
    assert len(payloads) == n
    return payloads


def _garbage(c, source):
    active = _active(c, source)
    return [p for p in _payloads(c) if p["source"] == source and p.get("gen") != active]


class _Proxy:
    def __init__(self, inner, **overrides):
        self._inner = inner
        self._overrides = overrides

    def __getattr__(self, name):
        return self._overrides.get(name) or getattr(self._inner, name)


def test_concurrent_runs_last_commit_wins_inner_first():
    # A escribe un lote; B empieza y confirma entero; A confirma después y gana.
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def run_b():
        assert replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 7, at=-1, action=None, text="B"), batch_size=4) == 7

    replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 10, at=6, action=run_b, text="A"), batch_size=4)
    assert {p["text"] for p in _only_active(c, "x/a.md", 10)} == {"A"}
    # B no era la P0 de A: queda como resto invisible (hasta --reset).
    assert {p["text"] for p in _garbage(c, "x/a.md")} == {"B"}
    assert _pending(c) == []


def test_concurrent_runs_last_commit_wins_outer_last():
    # B escribe un lote; A empieza y confirma entero mientras; B confirma después y gana.
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def run_a():
        assert replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 10, at=-1, action=None, text="A"), batch_size=4) == 10
        # Los lotes ya escritos de B (en curso) no se tocan en la limpieza de A.
        assert sum(p.get("text") == "B" for p in _payloads(c)) == 4

    replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 7, at=5, action=run_a, text="B"), batch_size=4)
    assert {p["text"] for p in _only_active(c, "x/a.md", 7)} == {"B"}


def test_cleanup_of_earlier_run_never_deletes_later_committed_generation():
    # Intercalado del hallazgo: A confirma y empieza su limpieza; justo antes de su
    # borrado, B confirma y limpia; después borra A. B debe seguir activa y entera.
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    fired = []

    def delete(collection_name, *a, **k):
        if collection_name == "docs" and not fired:
            fired.append(True)
            assert replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 7, at=-1, action=None, text="B")) == 7
        return c.delete(collection_name, *a, **k)

    replace_source(_Proxy(c, delete=delete), "docs", "x/a.md", _items_then("x/a.md", 10, at=-1, action=None, text="A"))
    assert fired
    assert {p["text"] for p in _only_active(c, "x/a.md", 7)} == {"B"}


def test_cleanup_order_reversed_keeps_last_commit():
    # Orden inverso: B confirma y limpia antes de que A confirme; A (P0 anterior a B)
    # confirma después y gana; B queda como resto invisible.
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def run_b():
        replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 7, at=-1, action=None, text="B"))

    replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 10, at=9, action=run_b, text="A"))
    assert {p["text"] for p in _only_active(c, "x/a.md", 10)} == {"A"}
    assert {p["text"] for p in _garbage(c, "x/a.md")} == {"B"}


def test_superseded_unobserved_generation_stays_as_garbage():
    # A lee P0=v0 y empieza; B (también con P0=v0) confirma entero; A confirma: B
    # no fue observada por A, así que queda como resto (invisible).
    c = _client_with([])
    replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 2, at=-1, action=None, text="v0"))

    def run_b():
        replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 3, at=-1, action=None, text="B"))

    replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 4, at=1, action=run_b, text="A"))
    assert {p["text"] for p in _only_active(c, "x/a.md", 4)} == {"A"}
    assert sorted(p["text"] for p in _garbage(c, "x/a.md")) == ["B"] * 3


def test_failed_newer_run_leaves_committed_generation_active():
    c = _client_with([])
    replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 3, at=-1, action=None, text="v1"))

    def failing():
        yield from _items_then("x/a.md", 2, at=-1, action=None, text="v2")
        raise RuntimeError("falla")

    with pytest.raises(RuntimeError):
        replace_source(c, "docs", "x/a.md", failing())
    assert {p["text"] for p in _only_active(c, "x/a.md", 3)} == {"v1"}
    assert _pending(c) == []


def test_empty_generation_is_skipped_and_keeps_committed_content(caplog):
    # Regresión: un PDF escaneado ingerido con --ocr y reingerido sin --ocr produce
    # 0 fragmentos; el documento no debe desaparecer de las búsquedas.
    c = _client_with([])
    assert replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 3, at=-1, action=None, text="ocr")) == 3
    active = _active(c, "x/a.md")
    with caplog.at_level(logging.WARNING):
        assert replace_source(c, "docs", "x/a.md", iter(())) == 0
    assert _active(c, "x/a.md") == active
    assert {p["text"] for p in _only_active(c, "x/a.md", 3)} == {"ocr"}
    assert _garbage(c, "x/a.md") == [] and _pending(c) == []
    assert any("x/a.md" in r.getMessage() and "3 puntos visibles" in r.getMessage() for r in caplog.records)


def test_empty_generation_is_skipped_and_keeps_legacy_points(caplog):
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(3)])
    with caplog.at_level(logging.WARNING):
        assert replace_source(c, "docs", "x/a.md", iter(())) == 0
    assert _active(c, "x/a.md") is None and _pending(c) == []
    assert [p.get("gen") for p in _payloads(c)] == [None] * 3
    assert "3 puntos visibles" in caplog.text


def test_empty_generation_commit_hides_previous_content_only_when_allowed():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    assert replace_source(c, "docs", "x/a.md", iter(()), allow_empty=True) == 0
    assert _active(c, "x/a.md") is not None
    assert [p for p in _payloads(c) if p["source"] == "x/a.md"] == []


def test_own_points_deleted_concurrently_are_not_committed():
    c = _client_with([("x/a.md", "x/a.md:1:0")])

    def delete_one_of_mine():
        pts, _ = c.scroll("docs", limit=100, with_payload=True)
        mine = [p.id for p in pts if p.payload.get("gen")]
        c.delete("docs", points_selector=qm.PointIdsList(points=mine[:1]))

    with pytest.raises(RuntimeError, match="incompleta"):
        replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 6, at=5, action=delete_one_of_mine), batch_size=4)
    assert _active(c, "x/a.md") is None and _pending(c) == []
    assert [p.get("gen") for p in _payloads(c)] == [None]


def test_cleanup_failure_after_commit_keeps_published_generation():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    meta = meta_collection("docs")

    def delete(collection_name, *a, **k):
        if collection_name == meta:
            raise RuntimeError("fallo borrando marcadores")
        return c.delete(collection_name, *a, **k)

    assert replace_source(_Proxy(c, delete=delete), "docs", "x/a.md", _items("x/a.md", 7), batch_size=4) == 7
    assert _active(c, "x/a.md") is not None
    # Sin limpieza: siguen los puntos antiguos, pero solo la generación activa es visible.
    assert len(_payloads(c)) == 12


def _pointer_upsert(c, *, apply, exc=TimeoutError):
    meta = meta_collection("docs")

    def upsert(collection_name, *a, **k):
        points = k.get("points") or []
        if collection_name == meta and points and points[0].payload.get("kind") == "active":
            if apply:
                c.upsert(collection_name, *a, **k)
            raise exc("respuesta perdida") if exc is not KeyboardInterrupt else KeyboardInterrupt
        return c.upsert(collection_name, *a, **k)

    return upsert


def test_commit_upsert_applied_but_raising_is_treated_as_committed():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    assert replace_source(_Proxy(c, upsert=_pointer_upsert(c, apply=True)), "docs", "x/a.md", _items("x/a.md", 7), batch_size=4) == 7
    _only_active(c, "x/a.md", 7)
    assert _pending(c) == []


def test_commit_upsert_not_applied_keeps_points_invisible_and_old_active():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    with pytest.raises(TimeoutError):
        replace_source(_Proxy(c, upsert=_pointer_upsert(c, apply=False)), "docs", "x/a.md", _items("x/a.md", 7), batch_size=4)
    # No se borran los puntos propios (una escritura retrasada podría aplicarse
    # después) ni los antiguos; sin puntero, solo los antiguos son visibles.
    payloads = _payloads(c)
    assert sum("gen" in p for p in payloads) == 7 and sum("gen" not in p for p in payloads) == 5
    assert _active(c, "x/a.md") is None and _pending(c) == []


def test_commit_state_unknown_keeps_points():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    commit_attempted = []
    failing_upsert = _pointer_upsert(c, apply=False)

    def upsert(*a, **k):
        points = k.get("points") or []
        if points and points[0].payload.get("kind") == "active":
            commit_attempted.append(True)
        return failing_upsert(*a, **k)

    def retrieve(*a, **k):
        if commit_attempted:
            raise ConnectionError("Qdrant no responde")
        return c.retrieve(*a, **k)

    with pytest.raises(TimeoutError):
        replace_source(_Proxy(c, upsert=upsert, retrieve=retrieve), "docs", "x/a.md", _items("x/a.md", 7), batch_size=4)
    assert sum("gen" in p for p in _payloads(c)) == 7
    assert _active(c, "x/a.md") is None


def test_keyboard_interrupt_during_applied_commit_keeps_generation_and_propagates():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    proxy = _Proxy(c, upsert=_pointer_upsert(c, apply=True, exc=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        replace_source(proxy, "docs", "x/a.md", _items("x/a.md", 7), batch_size=4)
    gens = {p.get("gen") for p in _payloads(c) if "gen" in p}
    assert gens == {_active(c, "x/a.md")}


def test_meta_collection_creation_race_is_tolerated():
    c = _client_with([("x/a.md", "x/a.md:1:0")])
    calls: list[str] = []

    def collection_exists(name):
        if name == meta_collection("docs") and not calls:
            calls.append(name)
            return False
        return c.collection_exists(name)

    def create_collection(name, *a, **k):
        c.create_collection(name, *a, **k)  # la crea "la otra ingesta"
        raise RuntimeError("Collection already exists")

    proxy = _Proxy(c, collection_exists=collection_exists, create_collection=create_collection)
    assert replace_source(proxy, "docs", "x/a.md", _items("x/a.md", 3), batch_size=4) == 3
    _only_active(c, "x/a.md", 3)


def test_purge_legacy_never_deletes_new_scheme_points():
    c = _client_with([])
    replace_source(c, "docs", "a.md", _items("a.md", 3))
    purge_legacy(c, "docs", ["x/a.md"])
    assert sum(p["source"] == "a.md" for p in _payloads(c)) == 3


def test_purge_legacy_still_removes_pre_scheme_points():
    c = _client_with([("a.md", "a.md:1:0")])
    purge_legacy(c, "docs", ["x/a.md"])
    assert _payloads(c) == []


def test_legacy_purge_is_opt_in():
    from reconcile import finalize_ingest, migrate_legacy_enabled

    c = _client_with([("a.md", "a.md:1:0")])
    finalize_ingest(c, "docs", ["x/a.md"])  # por defecto: nunca purga
    assert len(_payloads(c)) == 1
    finalize_ingest(c, "docs", ["x/a.md"], migrate_legacy=migrate_legacy_enabled(True, env={}))
    assert _payloads(c) == []
    assert migrate_legacy_enabled(False, env={}) is False
    assert migrate_legacy_enabled(False, env={"MIGRATE_LEGACY": "1"}) is True


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect in the local Qdrant")
def test_ensure_indexes_is_idempotent_and_creates_meta_collection():
    from reconcile import ensure_indexes

    c = _client_with([])
    ensure_indexes(c, "docs")
    ensure_indexes(c, "docs")  # volver a crear los mismos índices no es un error
    assert c.collection_exists(meta_collection("docs"))
    assert replace_source(c, "docs", "a.md", _items("a.md", 2)) == 2
    _only_active(c, "a.md", 2)


def test_ensure_indexes_failure_is_logged_not_raised(caplog):
    from reconcile import ensure_indexes

    c = _client_with([])

    def create_payload_index(*a, **k):
        raise RuntimeError("sin permisos")

    with caplog.at_level(logging.WARNING):
        ensure_indexes(_Proxy(c, create_payload_index=create_payload_index), "docs")
    assert caplog.text.count("No se pudo crear el índice keyword") == 3
    assert c.collection_exists(meta_collection("docs"))


def test_reset_collection_drops_documents_and_records():
    from reconcile import reset_collection

    c = _client_with([("a.md", "a.md:1:0")])
    replace_source(c, "docs", "b.md", _items("b.md", 2))
    reset_collection(c, "docs")
    assert not c.collection_exists("docs") and not c.collection_exists(meta_collection("docs"))
