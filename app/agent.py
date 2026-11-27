import logging
from collections import OrderedDict
from functools import lru_cache
from typing import Any

from loading import load_once
from mcp_tools import doc_search
from models import Citation
from settings import settings

logger = logging.getLogger(__name__)


def _compact(text: str, max_chars: int = 900) -> str:
    text = " ".join(text.split())
    return text[:max_chars].rstrip() + ("..." if len(text) > max_chars else "")


@load_once
def _hf_seq2seq(model_id: str) -> tuple[Any, Any]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    return tokenizer, model


#: Tokens de entrada que admite el modelo seq2seq (flan-t5); el resto se trunca por la derecha.
HF_MAX_INPUT_TOKENS = 512


def _hf_prompt(question: str, body: str) -> str:
    """Prompt para el modelo HF con la pregunta delante del contexto.

    El tokenizador trunca a `HF_MAX_INPUT_TOKENS` quitando tokens del final. Con la
    pregunta al final, detrás de hasta k fragmentos de 900 caracteres (mucho más de
    512 tokens con k=5), el modelo nunca la veía: generaba a partir del contexto
    solo y la "respuesta" no contestaba a lo preguntado. Así lo que se recorta es la
    cola del contexto, los fragmentos peor puntuados. Es además el orden con el que
    se entrenó T5 ("question: ... context: ...").
    """
    return f"Pregunta: {question}\n\nResponde en español usando solo este contexto:\n{body}"


def _generate_hf(model_id: str, question: str, body: str, max_new_tokens: int = 180) -> str:
    tokenizer, model = _hf_seq2seq(model_id)
    # Con la pregunta delante, una muy larga (AskRequest admite 4000 caracteres) llenaba la
    # entrada y el truncado se llevaba el contexto entero: el modelo generaba a partir de la
    # pregunta sola y /ask lo devolvía con las fuentes al lado. Si la pregunta ocupa más de
    # media entrada, no se genera ("") y /ask responde en modo extractivo.
    question_tokens = len(tokenizer(_hf_prompt(question, ""))["input_ids"])
    if question_tokens > HF_MAX_INPUT_TOKENS // 2:
        logger.info("Question too long for %s (%d tokens); extractive answer", model_id, question_tokens)
        return ""
    prompt = _hf_prompt(question, body)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=HF_MAX_INPUT_TOKENS)
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return str(tokenizer.decode(output_ids[0], skip_special_tokens=True)).strip()


@lru_cache(maxsize=1)
def _langfuse_client(public_key: str, secret_key: str, host: str) -> Any:
    from langfuse import Langfuse

    return Langfuse(public_key=public_key, secret_key=secret_key, host=host)


def _record_langfuse_trace(question: str, k: int, final_answer: str, citations_count: int) -> None:
    if not settings.enable_langfuse or not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return
    try:
        client = _langfuse_client(
            settings.langfuse_public_key,
            settings.langfuse_secret_key,
            settings.langfuse_host,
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
            generated = _generate_hf(settings.hf_model_id, question, body, max_new_tokens=180)
            if generated:
                final = f"{generated}\n\nFuentes:\n{body}"
        except Exception:  # si el modelo HF no está disponible en local, cae al modo extractivo
            # Sin traza, un LLM_PROVIDER=hf mal configurado (modelo inexistente, sin
            # red, OOM) pasaba desapercibido: /ask respondía en extractivo sin aviso.
            logger.warning("HF generation failed (model=%s); falling back to extractive answer", settings.hf_model_id, exc_info=True)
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
