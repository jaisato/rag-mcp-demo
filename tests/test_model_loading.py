"""Los modelos se cargan una sola vez aunque las primeras peticiones lleguen a la vez."""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import agent
import mcp_tools


def _slow_factory(built):
    lock = threading.Lock()

    class Slow:
        def __init__(self, *args, **kwargs):
            # Lo bastante lento para que los demás hilos lleguen mientras carga.
            time.sleep(0.05)
            with lock:
                built.append(self)

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    return Slow


def _in_parallel(fn, workers=8):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda _: fn(), range(workers)))


@pytest.mark.parametrize("loader", ["embedder", "reranker"])
def test_sentence_transformers_models_load_once(monkeypatch, loader):
    built = []
    fake = _slow_factory(built)
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=fake, CrossEncoder=fake))
    monkeypatch.setattr(mcp_tools.settings, "enable_reranker", True)
    getattr(mcp_tools, loader).cache_clear()
    try:
        models = _in_parallel(getattr(mcp_tools, loader))
    finally:
        getattr(mcp_tools, loader).cache_clear()
    assert len(built) == 1
    assert all(model is built[0] for model in models)


def test_hf_model_loads_once(monkeypatch):
    built = []
    fake = _slow_factory(built)
    monkeypatch.setitem(sys.modules, "transformers",
                        SimpleNamespace(AutoTokenizer=fake, AutoModelForSeq2SeqLM=fake))
    agent._hf_seq2seq.cache_clear()
    try:
        pairs = _in_parallel(lambda: agent._hf_seq2seq("google/flan-t5-base"))
    finally:
        agent._hf_seq2seq.cache_clear()
    # Un tokenizer y un modelo, compartidos por todas las peticiones.
    assert len(built) == 2
    assert all(pair == pairs[0] for pair in pairs)
