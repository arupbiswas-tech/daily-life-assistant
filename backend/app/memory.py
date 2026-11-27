"""Long-term memory: notes stored in Chroma and found by meaning (semantic search).

Embeddings are made locally with Chroma's default model (all-MiniLM-L6-v2),
so no extra API key is needed. The model (~80 MB) downloads on first use.
"""

import uuid
from datetime import datetime
from functools import lru_cache

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from .config import get_settings


@lru_cache
def chroma_collection(name: str) -> Collection:
    """A Chroma collection using local embeddings and cosine similarity."""
    settings = get_settings()
    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return client.get_or_create_collection(
        name=name,
        embedding_function=DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )


def get_collection() -> Collection:
    """The collection that holds the user's notes."""
    return chroma_collection(get_settings().chroma_collection)


def save_note(text: str) -> dict:
    note = {
        "id": str(uuid.uuid4()),
        "text": text,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    get_collection().add(
        ids=[note["id"]],
        documents=[text],
        metadatas=[{"created_at": note["created_at"]}],
    )
    return note


def search_notes(query: str, k: int = 3) -> list[dict]:
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []
    res = collection.query(query_texts=[query], n_results=min(k, count))
    notes = []
    for note_id, text, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
    ):
        notes.append(
            {
                "id": note_id,
                "text": text,
                "created_at": meta.get("created_at"),
                "relevance": round(1 - dist, 3),  # cosine similarity, 1.0 = identical
            }
        )
    return notes


def recent_notes(limit: int = 20) -> list[dict]:
    res = get_collection().get(include=["documents", "metadatas"])
    notes = [
        {"id": i, "text": t, "created_at": m.get("created_at")}
        for i, t, m in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
    ]
    notes.sort(key=lambda n: n["created_at"] or "", reverse=True)
    return notes[:limit]


def get_note(note_id: str) -> dict:
    res = get_collection().get(ids=[note_id], include=["documents"])
    return {"id": note_id, "text": res["documents"][0]} if res["ids"] else {}


def delete_note(note_id: str) -> bool:
    if not get_note(note_id):
        return False
    get_collection().delete(ids=[note_id])
    return True
