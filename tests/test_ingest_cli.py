"""`ingest.py` de principio a fin con Qdrant en memoria y un modelo de embeddings falso."""

import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

INGEST = Path(__file__).resolve().parents[1] / "ingest"
sys.path.insert(0, str(INGEST))


class _FakeVector(list):
    def tolist(self):
        return list(self)


class _FakeModel:
    def __init__(self, model_id):
        self.model_id = model_id

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, text, normalize_embeddings=True):
        return _FakeVector([0.6, 0.8])


@pytest.fixture
def ingest_cli(monkeypatch):
    pytest.importorskip("utils")  # pytesseract, pdf2image, bs4... de ingest/requirements.txt
    # La imagen de ingesta trae sentence-transformers (torch); aquí basta un modelo falso.
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_FakeModel))
    spec = importlib.util.spec_from_file_location("ingest_cli_under_test", INGEST / "ingest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = QdrantClient(":memory:")
    monkeypatch.setattr(module, "QdrantClient", lambda url: client)
    module.qdrant_for_tests = client
    return module


def _sources(client):
    points, _ = client.scroll("docs", limit=100, with_payload=True)
    return sorted({p.payload["source"] for p in points})


def test_un_fichero_ilegible_no_aborta_la_ingesta_de_los_demas(ingest_cli, tmp_path, monkeypatch, caplog):
    # Antes la excepción de pypdf salía de main(): los ficheros de detrás no se ingerían.
    (tmp_path / "a_roto.pdf").write_bytes(b"esto no es un PDF")
    (tmp_path / "b.md").write_text("# Guardias\n\nLas guardias se pagan aparte.", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ingest.py", "--input", str(tmp_path), "--collection", "docs"])

    with caplog.at_level(logging.WARNING, logger="ingest"), pytest.raises(SystemExit) as exit_info:
        ingest_cli.main()

    assert exit_info.value.code == 1  # make ingest sigue avisando de que algo falló
    assert _sources(ingest_cli.qdrant_for_tests) == ["b.md"]
    assert "Se omite a_roto.pdf" in caplog.text


def test_sin_ficheros_ilegibles_la_ingesta_termina_bien_y_aplica_la_migracion(ingest_cli, tmp_path, monkeypatch):
    (tmp_path / "b.md").write_text("Las guardias se pagan aparte.", encoding="utf-8")
    finalized = []
    monkeypatch.setattr(ingest_cli, "finalize_ingest", lambda *args, **kwargs: finalized.append(args[2]))
    monkeypatch.setattr(sys, "argv", ["ingest.py", "--input", str(tmp_path), "--collection", "docs"])

    ingest_cli.main()

    assert _sources(ingest_cli.qdrant_for_tests) == ["b.md"]
    assert finalized == [["b.md"]]


def test_con_un_fichero_ilegible_no_se_purgan_los_restos_antiguos(ingest_cli, tmp_path, monkeypatch):
    # La purga de --migrate-legacy borraría la versión antigua del fichero que no se pudo leer.
    sub = tmp_path / "x"
    sub.mkdir()
    (sub / "roto.pdf").write_bytes(b"%PDF-1.4 truncado")
    finalized = []
    monkeypatch.setattr(ingest_cli, "finalize_ingest", lambda *args, **kwargs: finalized.append(args[2]))
    monkeypatch.setattr(sys, "argv", ["ingest.py", "--input", str(tmp_path), "--collection", "docs",
                                      "--migrate-legacy"])

    with pytest.raises(SystemExit):
        ingest_cli.main()

    assert finalized == []
