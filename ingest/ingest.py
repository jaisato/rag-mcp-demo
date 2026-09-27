import argparse, os, uuid
from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sentence_transformers import SentenceTransformer
from utils import extract_text, chunk_text
from reconcile import purge_file, purge_legacy

load_dotenv("/work/.env")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/work/data/raw")
    p.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "docs"))
    p.add_argument("--chunk", type=int, default=900)
    p.add_argument("--overlap", type=int, default=120)
    p.add_argument("--ocr", action="store_true")
    args = p.parse_args()
    if args.chunk <= 0 or not 0 <= args.overlap < args.chunk:
        p.error("--chunk debe ser > 0 y 0 <= --overlap < --chunk")

    qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://qdrant:6333"))
    model_id = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    model = SentenceTransformer(model_id)
    dim = model.get_sentence_embedding_dimension()

    if not qdrant.collection_exists(args.collection):
        qdrant.create_collection(args.collection, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))

    root = Path(args.input)
    paths = sorted(x for x in root.glob("**/*") if x.is_file() and x.suffix.lower() in {".pdf", ".txt", ".md", ".html", ".htm"})
    # Los puntos ya no se identifican por path.name: elimina los que dejó el
    # esquema antiguo para ficheros en subcarpetas, o quedarían duplicados.
    purge_legacy(qdrant, args.collection, [x.relative_to(root).as_posix() for x in paths])
    points = []
    for path in paths:
        # Relative path, not path.name: two files with the same name in
        # different subfolders produced identical point ids and silently
        # overwrote each other in Qdrant.
        source = path.relative_to(root).as_posix()
        purge_file(qdrant, args.collection, source)
        for page, text in extract_text(path, ocr=args.ocr):
            for n, chunk in enumerate(chunk_text(text, args.chunk, args.overlap)):
                emb = model.encode(chunk, normalize_embeddings=True).tolist()
                cid = f"{source}:{page}:{n}"
                points.append(qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)), vector=emb, payload={
                    "source": source, "page": page, "chunk_id": cid, "text": chunk
                }))
                if len(points) >= 64:
                    qdrant.upsert(args.collection, points=points); points=[]
    if points:
        qdrant.upsert(args.collection, points=points)
    print(f"Ingestados {len(paths)} ficheros en colección {args.collection}")

if __name__ == "__main__":
    main()
