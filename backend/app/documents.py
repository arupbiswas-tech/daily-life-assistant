"""Chat with your documents (RAG).

Upload -> extract text per page -> split into overlapping chunks -> embed and store in
Chroma with the file name and page number -> search by meaning, with a citation label
for every result so the agent can say exactly where an answer came from.
"""

import io
import uuid
from datetime import datetime
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from . import db
from .config import get_settings
from .memory import chroma_collection

SUPPORTED_TYPES = {".pdf", ".txt", ".md"}
BATCH_SIZE = 100  # chunks per Chroma write


class DocumentError(ValueError):
    """A problem with an uploaded file that the user can fix (shown to them as-is)."""


def collection():
    return chroma_collection(get_settings().chroma_documents_collection)


def ingest(filename: str, data: bytes) -> dict:
    """Index a file so the agent can search it. Re-uploading a file name replaces it."""
    settings = get_settings()
    filename = Path(filename or "document").name[:200]
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise DocumentError(f"Unsupported file type {suffix or '(none)'}. Use PDF, TXT or MD.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise DocumentError(f"File is larger than {settings.max_upload_mb} MB.")

    pages = _extract_pages(data) if suffix == ".pdf" else [(0, _decode_text(data))]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    chunks = [
        (page, chunk)
        for page, text in pages
        for chunk in splitter.split_text(text)
        if chunk.strip()
    ]
    if not chunks:
        raise DocumentError(
            "No text found in this file. Scanned PDFs (images of text) aren't supported yet."
        )

    for old in db.find_documents_by_filename(filename):
        delete(old["id"])

    doc_id = uuid.uuid4().hex[:12]
    col = collection()
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        col.add(
            ids=[f"{doc_id}-{start + i}" for i in range(len(batch))],
            documents=[text for _, text in batch],
            metadatas=[
                {"doc_id": doc_id, "filename": filename, "page": page, "chunk": start + i}
                for i, (page, _) in enumerate(batch)
            ],
        )

    doc = {
        "id": doc_id,
        "filename": filename,
        "pages": max(len(pages), 1),
        "chunks": len(chunks),
        "size_bytes": len(data),
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
    }
    db.add_document(doc)
    return doc


def search(query: str, k: int = 5) -> list[dict]:
    """Most relevant chunks for the query, each with a ready-made citation label."""
    col = collection()
    count = col.count()
    if count == 0:
        return []
    res = col.query(query_texts=[query], n_results=min(k, count))
    results = [
        {
            "cite_as": cite_label(meta["filename"], meta["page"]),
            "filename": meta["filename"],
            "page": meta["page"] or None,
            "text": text,
            "relevance": round(1 - dist, 3),
        }
        for text, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        )
    ]
    # Drop weak matches (they only add noise), but always keep the best one
    min_relevance = get_settings().min_relevance
    return results[:1] + [r for r in results[1:] if r["relevance"] >= min_relevance]


def delete(doc_id: str) -> bool:
    collection().delete(where={"doc_id": doc_id})
    return db.delete_document(doc_id)


def cite_label(filename: str, page: int) -> str:
    """'manual.pdf, p. 3' for PDFs; just the file name for text files (page 0)."""
    return f"{filename}, p. {page}" if page else filename


def _extract_pages(data: bytes) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("This PDF is password-protected.")
        return [(n, page.extract_text() or "") for n, page in enumerate(reader.pages, start=1)]
    except PdfReadError as exc:
        raise DocumentError(f"Could not read this PDF: {exc}") from exc


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")
