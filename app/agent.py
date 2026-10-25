import logging
from collections import OrderedDict
from functools import lru_cache
from typing import Any

from mcp_tools import doc_search
from models import Citation
from settings import settings

logger = logging.getLogger(__name__)


def _compact(text: str, max_chars: int = 900) -> str:
    text = " ".join(text.split())
    return text[:max_chars].rstrip() + ("..." if len(text) > max_chars else "")


@lru_cache(maxsize=1)
def _hf_generator(model_id: str) -> Any:
    from transformers import pipeline

    return pipeline("text2text-generation", model=model_id)


def _record_langfuse_trace(question: str, k: int, final_answer: str, citations_count: int) -> None:
    if not settings.enable_langfuse or not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        client.trace(
            name="rag_ask",
            input={"question_length": len(question), "k": k},
            output={"answer_length": len(final_answer), "citations_count": citations_count},
        )
    except Exception as exc:  # noqa: BLE001 - la telemetría de Langfuse es opcional y nunca debe tumbar /ask
        logger.debug("Langfuse trace skipped: %s", exc)


def answer(question: str, k: int = 5) -> dict:
    result = doc_search(question, k=k)
    items = result["items"]
    if not items:
        return {"answer": "No hay suficiente evidencia en los documentos indexados para responder.", "citations": [], "items": []}

    citations = OrderedDict()
    fragments = []
    for i, it in enumerate(items, 1):
        page = it["cursor"].get("page")
        chunk = it["cursor"].get("chunk_id")
        source = it["source"]
        key = (source, page, chunk)
        citations[key] = Citation(source=source, page=page, chunk_id=chunk).model_dump()
        ref = f"[{source} p.{page}]" if page else f"[{source}]"
        fragments.append(f"{i}. {_compact(it['text'])} {ref}")

    body = "\n".join(fragments)
    final: str | None = None
    if settings.llm_provider.lower() == "hf":
        try:
            gen = _hf_generator(settings.hf_model_id)
            prompt = f"Responde en español usando solo este contexto:\n{body}\n\nPregunta: {question}\nRespuesta:"
            out = gen(prompt, max_new_tokens=180)
            if isinstance(out, list) and out and isinstance(out[0], dict):
                generated = str(out[0].get("generated_text", "")).strip()
                if generated:
                    final = f"{generated}\n\nFuentes:\n{body}"
        except Exception:  # noqa: BLE001 - si el modelo HF no está disponible en local, cae al modo extractivo
            final = None

    if final is None:
        # Agente extractivo por defecto: robusto, local y sin alucinaciones.
        final = (
            "Respuesta basada exclusivamente en los fragmentos recuperados:\n\n"
            f"{body}\n\n"
            "Conclusión: revisa las citas anteriores para validar el contexto exacto. "
            "Si necesitas una respuesta más generativa, activa LLM_PROVIDER=hf en .env."
        )
    citations_list = list(citations.values())
    _record_langfuse_trace(question, k, final, len(citations_list))
    return {"answer": final, "citations": citations_list, "items": items}
