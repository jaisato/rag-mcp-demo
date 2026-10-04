from collections import OrderedDict

from mcp_tools import doc_search
from models import Citation


def _compact(text: str, max_chars: int = 900) -> str:
    text = " ".join(text.split())
    return text[:max_chars].rstrip() + ("..." if len(text) > max_chars else "")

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

    # Agente extractivo por defecto: robusto, local y sin alucinaciones.
    body = "\n".join(fragments)
    final = (
        "Respuesta basada exclusivamente en los fragmentos recuperados:\n\n"
        f"{body}\n\n"
        "Conclusión: revisa las citas anteriores para validar el contexto exacto. "
        "Si necesitas una respuesta más generativa, activa LLM_PROVIDER=hf en .env."
    )
    return {"answer": final, "citations": list(citations.values()), "items": items}
