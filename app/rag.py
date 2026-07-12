"""RAG pipeline: PDF ingestion, chunking, and semantic search over ChromaDB.

Embeddings use Chroma's default local model (all-MiniLM-L6-v2 via ONNX),
so no external embedding API is needed.
"""

import io
import re
from pathlib import Path

import chromadb
from pypdf import PdfReader

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"

CHUNK_SIZE = 1400   # characters per chunk (~350 tokens)
CHUNK_OVERLAP = 200

_client = chromadb.PersistentClient(path=str(DATA_DIR))
_collection = _client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"},
)


def _chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks, preferring sentence boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            # try to break at the last sentence end within the window
            window = text[start:end]
            last_period = window.rfind(". ")
            if last_period > CHUNK_SIZE // 2:
                end = start + last_period + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 50]


def ingest_pdf(file_bytes: bytes, doc_name: str) -> dict:
    """Extract text from a PDF page by page, chunk it, and index the chunks."""
    reader = PdfReader(io.BytesIO(file_bytes))
    ids, docs, metas = [], [], []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for i, chunk in enumerate(_chunk_text(text)):
            ids.append(f"{doc_name}::p{page_num}::c{i}")
            docs.append(chunk)
            metas.append({"doc": doc_name, "page": page_num})
    if not docs:
        raise ValueError("No extractable text found in this PDF (it may be a scanned image).")
    # replace any previous version of the same document
    delete_document(doc_name)
    # Chroma batches large adds fine, but keep it explicit
    _collection.add(ids=ids, documents=docs, metadatas=metas)
    return {"doc": doc_name, "pages": len(reader.pages), "chunks": len(docs)}


def search(query: str, doc_name: str | None = None, k: int = 6) -> list[dict]:
    """Semantic search across indexed chunks. Optionally scoped to one document."""
    where = {"doc": doc_name} if doc_name else None
    res = _collection.query(query_texts=[query], n_results=k, where=where)
    results = []
    for text, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append({
            "text": text,
            "doc": meta["doc"],
            "page": meta["page"],
            "relevance": round(1 - dist, 3),
        })
    return results


def list_documents() -> list[dict]:
    """List indexed documents with their chunk counts."""
    items = _collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in items["metadatas"]:
        counts[meta["doc"]] = counts.get(meta["doc"], 0) + 1
    return [{"doc": name, "chunks": n} for name, n in sorted(counts.items())]


def delete_document(doc_name: str) -> None:
    _collection.delete(where={"doc": doc_name})
