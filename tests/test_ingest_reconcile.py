import sys
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
from reconcile import legacy_sources, meta_collection, purge_legacy, replace_source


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


def _payloads(c):
    pts, _ = c.scroll("docs", limit=500, with_payload=True)
    return [p.payload for p in pts]


def test_success_leaves_only_the_new_generation():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(10)] + [("y/a.md", "y/a.md:1:0")])
    assert replace_source(c, "docs", "x/a.md", _items("x/a.md", 70)) == 70
    xs = [p for p in _payloads(c) if p["source"] == "x/a.md"]
    assert len(xs) == 70
    assert len({p["gen"] for p in xs}) == 1
    assert sum(p["source"] == "y/a.md" for p in _payloads(c)) == 1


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


def _items_then(source, n, *, at, action):
    for i in range(n):
        if i == at:
            action()
        cid = f"{source}:1:{i}"
        yield cid, [0.1, 0.2], {"source": source, "chunk_id": cid}


def _only_generation(c, gen_ts, n):
    payloads = [p for p in _payloads(c) if p["source"] == "x/a.md"]
    assert len(payloads) == n
    assert {p.get("gen_ts") for p in payloads} == {gen_ts}
    assert len({p["gen"] for p in payloads}) == 1


def test_concurrent_newer_run_finishing_first_wins():
    # A (ts=1) escribe un lote; B (ts=2) empieza y termina entero; A termina después.
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def run_b():
        assert replace_source(c, "docs", "x/a.md", _items("x/a.md", 7), batch_size=4, gen_ts=2) == 7

    assert replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 10, at=6, action=run_b), batch_size=4, gen_ts=1) == 0
    _only_generation(c, 2, 7)


def test_newer_partial_does_not_supersede_older_complete_until_it_completes():
    # B (ts=2) escribe un lote; A (ts=1) termina entero mientras: A se mantiene
    # (B aún puede fallar). Cuando B termina, borra a A.
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def run_a():
        assert replace_source(c, "docs", "x/a.md", _items("x/a.md", 10), batch_size=4, gen_ts=1) == 10
        assert sum(p.get("gen_ts") == 1 for p in _payloads(c)) == 10

    assert replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 7, at=5, action=run_a), batch_size=4, gen_ts=2) == 7
    _only_generation(c, 2, 7)


def test_newer_partial_that_fails_keeps_older_complete():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def failing_b():
        for i in range(7):
            if i == 5:
                assert replace_source(c, "docs", "x/a.md", _items("x/a.md", 10), batch_size=4, gen_ts=1) == 10
                raise RuntimeError("B falla")
            cid = f"x/a.md:1:{i}"
            yield cid, [0.1, 0.2], {"source": "x/a.md", "chunk_id": cid}

    with pytest.raises(RuntimeError):
        replace_source(c, "docs", "x/a.md", failing_b(), batch_size=4, gen_ts=2)
    _only_generation(c, 1, 10)
    assert [(r["gen_ts"], r["complete"]) for r in _records(c)] == [(1, True)]


def test_equal_gen_ts_tie_leaves_exactly_one_generation():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    gens = []

    def run_a():
        replace_source(c, "docs", "x/a.md", _items("x/a.md", 10), batch_size=4, gen_ts=5)
        gens.append({p["gen"] for p in _payloads(c) if "gen" in p})

    replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 7, at=5, action=run_a), batch_size=4, gen_ts=5)
    payloads = _payloads(c)
    remaining = {p["gen"] for p in payloads}
    assert len(remaining) == 1
    assert len(payloads) in (7, 10)
    # Gana la mayor en el orden (gen_ts, gen).
    assert remaining == {max(gens[0] | remaining)}


def test_older_run_finishing_before_newer_writes_is_replaced_later():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def run_a():
        assert replace_source(c, "docs", "x/a.md", _items("x/a.md", 10), batch_size=4, gen_ts=1) == 10
        _only_generation(c, 1, 10)

    assert replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 7, at=0, action=run_a), batch_size=4, gen_ts=2) == 7
    _only_generation(c, 2, 7)


def _records(c):
    pts, _ = c.scroll(meta_collection("docs"), limit=100, with_payload=True)
    return [p.payload for p in pts]


def test_empty_newer_generation_that_completes_makes_older_run_withdraw():
    # B (ts=2) no genera fragmentos (fichero vaciado) y se publica mientras A (ts=1)
    # escribe: A debe retirarse al terminar aunque B no tenga puntos.
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def run_b():
        assert replace_source(c, "docs", "x/a.md", iter(()), batch_size=4, gen_ts=2) == 0

    assert replace_source(c, "docs", "x/a.md", _items_then("x/a.md", 10, at=6, action=run_b), batch_size=4, gen_ts=1) == 0
    assert [p for p in _payloads(c) if p["source"] == "x/a.md"] == []
    assert [(r["gen_ts"], r["complete"]) for r in _records(c)] == [(2, True)]


class _Proxy:
    def __init__(self, inner, **overrides):
        self._inner = inner
        self._overrides = overrides

    def __getattr__(self, name):
        return self._overrides.get(name) or getattr(self._inner, name)


def test_newer_run_failing_to_commit_does_not_make_older_withdraw():
    # B (ts=2) falla al escribir su registro de confirmación; justo antes, A (ts=1)
    # termina entero. Como B no llegó a confirmar, A no se retira.
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    meta = meta_collection("docs")

    def upsert(collection_name, *a, **k):
        points = k.get("points") or []
        if collection_name == meta and points and points[0].payload.get("complete") is True:
            assert replace_source(c, "docs", "x/a.md", _items("x/a.md", 10), batch_size=4, gen_ts=1) == 10
            raise RuntimeError("fallo al confirmar")
        return c.upsert(collection_name, *a, **k)

    with pytest.raises(RuntimeError):
        replace_source(_Proxy(c, upsert=upsert), "docs", "x/a.md", _items("x/a.md", 7), batch_size=4, gen_ts=2)
    _only_generation(c, 1, 10)
    assert [(r["gen_ts"], r["complete"]) for r in _records(c)] == [(1, True)]


def test_cleanup_failure_after_commit_keeps_published_generation():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    meta = meta_collection("docs")

    def delete(collection_name, *a, **k):
        if collection_name == meta:
            raise RuntimeError("fallo borrando registros")
        return c.delete(collection_name, *a, **k)

    assert replace_source(_Proxy(c, delete=delete), "docs", "x/a.md", _items("x/a.md", 7), batch_size=4, gen_ts=1) == 7
    _only_generation(c, 1, 7)
    assert [(r["gen_ts"], r["complete"]) for r in _records(c)] == [(1, True)]


def _meta_record_upsert(c, *, apply, raise_=True):
    meta = meta_collection("docs")

    def upsert(collection_name, *a, **k):
        points = k.get("points") or []
        if collection_name == meta and points and points[0].payload.get("complete") is True:
            if apply:
                c.upsert(collection_name, *a, **k)
            if raise_:
                raise TimeoutError("respuesta perdida")
            return None
        return c.upsert(collection_name, *a, **k)

    return upsert


def test_commit_upsert_applied_but_raising_is_treated_as_committed():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    proxy = _Proxy(c, upsert=_meta_record_upsert(c, apply=True))
    assert replace_source(proxy, "docs", "x/a.md", _items("x/a.md", 7), batch_size=4, gen_ts=1) == 7
    _only_generation(c, 1, 7)
    assert [(r["gen_ts"], r["complete"]) for r in _records(c)] == [(1, True)]


def test_commit_upsert_not_applied_rolls_back():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    proxy = _Proxy(c, upsert=_meta_record_upsert(c, apply=False))
    with pytest.raises(TimeoutError):
        replace_source(proxy, "docs", "x/a.md", _items("x/a.md", 7), batch_size=4, gen_ts=1)
    payloads = _payloads(c)
    assert len(payloads) == 5 and all("gen" not in p for p in payloads)
    assert _records(c) == []


def test_commit_state_unknown_keeps_points():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])

    def retrieve(*a, **k):
        raise ConnectionError("Qdrant no responde")

    proxy = _Proxy(c, upsert=_meta_record_upsert(c, apply=False), retrieve=retrieve)
    with pytest.raises(TimeoutError):
        replace_source(proxy, "docs", "x/a.md", _items("x/a.md", 7), batch_size=4, gen_ts=1)
    assert sum(p.get("gen_ts") == 1 for p in _payloads(c)) == 7


def test_meta_collection_creation_race_is_tolerated():
    c = _client_with([("x/a.md", "x/a.md:1:0")])

    def collection_exists(name):
        # La primera comprobación no ve la colección que otra ingesta está creando.
        if name == meta_collection("docs") and not calls:
            calls.append(name)
            return False
        return c.collection_exists(name)

    def create_collection(name, *a, **k):
        c.create_collection(name, *a, **k)  # la crea "la otra ingesta"
        raise RuntimeError("Collection already exists")

    calls: list[str] = []
    proxy = _Proxy(c, collection_exists=collection_exists, create_collection=create_collection)
    assert replace_source(proxy, "docs", "x/a.md", _items("x/a.md", 3), batch_size=4, gen_ts=1) == 3
    _only_generation(c, 1, 3)


def test_keyboard_interrupt_during_applied_commit_keeps_generation_and_propagates():
    c = _client_with([("x/a.md", f"x/a.md:1:{i}") for i in range(5)])
    meta = meta_collection("docs")

    def upsert(collection_name, *a, **k):
        points = k.get("points") or []
        if collection_name == meta and points and points[0].payload.get("complete") is True:
            c.upsert(collection_name, *a, **k)
            raise KeyboardInterrupt
        return c.upsert(collection_name, *a, **k)

    with pytest.raises(KeyboardInterrupt):
        replace_source(_Proxy(c, upsert=upsert), "docs", "x/a.md", _items("x/a.md", 7), batch_size=4, gen_ts=1)
    assert sum(p.get("gen_ts") == 1 for p in _payloads(c)) == 7
    assert [(r["gen_ts"], r["complete"]) for r in _records(c)] == [(1, True)]


def test_purge_legacy_never_deletes_new_scheme_points():
    # a.md de primer nivel ingerido con el esquema nuevo; después la raíz solo tiene x/a.md.
    c = _client_with([])
    replace_source(c, "docs", "a.md", _items("a.md", 3), gen_ts=1)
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


def test_reset_collection_drops_documents_and_records():
    from reconcile import reset_collection

    c = _client_with([("a.md", "a.md:1:0")])
    replace_source(c, "docs", "b.md", _items("b.md", 2), gen_ts=1)
    reset_collection(c, "docs")
    assert not c.collection_exists("docs") and not c.collection_exists(meta_collection("docs"))
