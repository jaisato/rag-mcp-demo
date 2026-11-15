"""Carga perezosa de modelos y clientes: una sola vez, aunque lleguen peticiones a la vez."""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import lru_cache, wraps
from typing import Any, TypeVar

T = TypeVar("T")


def load_once(fn: Callable[..., T]) -> Callable[..., T]:
    """`lru_cache(maxsize=1)` con un lock alrededor.

    FastAPI ejecuta los endpoints síncronos (`/ask`, `/tool.invoke`) en un pool de
    hilos, y `lru_cache` no impide que dos hilos calculen a la vez el mismo valor:
    la documentación lo advierte ("the wrapped function [may] be called more than
    once"). Las primeras peticiones simultáneas tras arrancar cargaban cada una su
    propio SentenceTransformer, CrossEncoder o modelo HF (flan-t5-base ronda 1 GB):
    picos de memoria, descargas duplicadas y riesgo de OOM. Con el lock, la primera
    carga y las demás esperan y reciben el mismo objeto; después solo cuesta
    adquirir el lock.
    """
    cached = lru_cache(maxsize=1)(fn)
    lock = threading.Lock()

    @wraps(fn)
    def wrapper(*args: Any) -> T:
        with lock:
            return cached(*args)

    wrapper.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
    return wrapper
