import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sentence_transformers import SentenceTransformer

from reconcile import (
    ensure_indexes,
    finalize_ingest,
    migrate_legacy_enabled,
    replace_source,
    reset_collection,
)
from utils import chunk_text, extract_text

load_dotenv("/work/.env")
logger = logging.getLogger("ingest")


class UnreadableDocument(Exception):
    """No se pudo extraer el texto del fichero (PDF corrupto, con contraseña de apertura...)."""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/work/data/raw")
    p.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "docs"))
    p.add_argument("--chunk", type=int, default=900)
    p.add_argument("--overlap", type=int, default=120)
    p.add_argument("--ocr", action="store_true")
    p.add_argument("--migrate-legacy", action="store_true",
                   help="Purga los puntos del esquema antiguo (path.name). Solo en la primera ingesta "
                        "tras actualizar y con la raíz de entrada original completa (o MIGRATE_LEGACY=1).")
    p.add_argument("--reset", action="store_true",
                   help="Borra la colección (y sus registros de generación) antes de ingerir.")
    p.add_argument("--allow-empty", action="store_true",
                   help="Publica también las generaciones vacías (ficheros sin ningún fragmento), lo que "
                        "retira su contenido anterior de las búsquedas. Por defecto esos ficheros se "
                        "omiten con un aviso y conservan lo ya indexado.")
    args = p.parse_args()
    if args.chunk <= 0 or not 0 <= args.overlap < args.chunk:
        p.error("--chunk debe ser > 0 y 0 <= --overlap < --chunk")

    qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://qdrant:6333"))
    model_id = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    model = SentenceTransformer(model_id)
    dim = model.get_sentence_embedding_dimension()

    if args.reset:
        reset_collection(qdrant, args.collection)
    if not qdrant.collection_exists(args.collection):
        qdrant.create_collection(args.collection, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))
    # Índices keyword para los filtros por `source`/`gen` (puntos) y `kind` (metadatos);
    # idempotente, también completa colecciones creadas por versiones anteriores.
    ensure_indexes(qdrant, args.collection)

    root = Path(args.input)
    paths = sorted(x for x in root.glob("**/*") if x.is_file() and x.suffix.lower() in {".pdf", ".txt", ".md", ".html", ".htm"})
    sources = [x.relative_to(root).as_posix() for x in paths]
    skipped = 0
    failed: list[str] = []
    for path, source in zip(paths, sources):
        # Relative path, not path.name: two files with the same name in
        # different subfolders produced identical point ids and silently
        # overwrote each other in Qdrant.
        def items(path=path, source=source):
            # extract_text devuelve todas las páginas de una vez: un fallo de lectura salta en el
            # primer next() de replace_source, antes de escribir nada en Qdrant.
            try:
                pages = extract_text(path, ocr=args.ocr)
            except Exception as exc:
                raise UnreadableDocument(str(exc)) from exc
            for page, text in pages:
                for n, chunk in enumerate(chunk_text(text, args.chunk, args.overlap)):
                    emb = model.encode(chunk, normalize_embeddings=True).tolist()
                    cid = f"{source}:{page}:{n}"
                    yield cid, emb, {"source": source, "page": page, "chunk_id": cid, "text": chunk}

        # Upsert primero y borrado de obsoletos después: un fallo a mitad no
        # deja el documento sin puntos buscables. Un fichero sin ningún fragmento
        # (p. ej. PDF escaneado sin --ocr) se omite con aviso salvo --allow-empty.
        # Un fichero ilegible (PDF corrupto o con contraseña de apertura) abortaba la
        # ingesta entera: los ficheros de detrás no se ingerían. Se omite con un aviso,
        # conserva lo que ya tuviera indexado y la ingesta termina con código 1.
        try:
            published = replace_source(qdrant, args.collection, source, items(), allow_empty=args.allow_empty)
        except UnreadableDocument as exc:
            logger.warning("Se omite %s: no se pudo leer (%s)", source, exc)
            failed.append(source)
            continue
        if published == 0 and not args.allow_empty:
            skipped += 1
    summary = f"Ingestados {len(paths) - skipped - len(failed)} ficheros en colección {args.collection}"
    if skipped:
        summary += f" ({skipped} sin fragmentos, omitidos; ver avisos)"
    if failed:
        # Sin finalize_ingest: la purga de restos antiguos solo es segura tras ingerir
        # todo sin errores (borraría la versión antigua de un fichero que no se pudo leer).
        print(f"{summary}; {len(failed)} ilegibles: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)
    # Solo tras ingerir todo sin errores y solo si se pide: la purga de puntos del
    # esquema antiguo (source/id = path.name) es ambigua (ver finalize_ingest).
    finalize_ingest(qdrant, args.collection, sources, migrate_legacy=migrate_legacy_enabled(args.migrate_legacy))
    print(summary)

if __name__ == "__main__":
    main()
