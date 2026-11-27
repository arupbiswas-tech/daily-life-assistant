"""Tools for searching the user's uploaded documents (RAG)."""

from langchain_core.tools import tool

from .. import db, documents
from ._util import as_json


@tool
def search_documents(query: str) -> str:
    """Search the user's uploaded documents (PDFs, manuals, bills, warranties, policies...)
    by meaning. Use this for any question their documents might answer.

    Each result has a `cite_as` label. Base your answer only on the result text, and cite
    every fact inline exactly like [cite_as], e.g. [warranty.pdf, p. 2].

    Args:
        query: What to look for, phrased as a question or keywords,
            e.g. "how long is the laptop warranty".
    """
    results = documents.search(query, k=5)
    return as_json(results, empty="No documents uploaded yet, or nothing relevant found.")


@tool
def list_documents() -> str:
    """List the documents the user has uploaded (file name, pages, upload date)."""
    docs = [
        {"filename": d["filename"], "pages": d["pages"], "uploaded_at": d["uploaded_at"]}
        for d in db.list_documents()
    ]
    return as_json(docs, empty="No documents uploaded yet.")
