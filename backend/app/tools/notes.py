"""Notes tools backed by the Chroma vector database."""

from langchain_core.tools import tool

from .. import memory
from ._util import as_json


@tool
def save_note(text: str) -> str:
    """Save a piece of information the user wants remembered for later
    (phone numbers, ideas, where something is kept, preferences, etc.).

    Args:
        text: The note, written as a complete, self-contained sentence.
    """
    return as_json(memory.save_note(text.strip()))


@tool
def search_notes(query: str) -> str:
    """Search the user's saved notes by meaning, not exact words.
    Use this whenever the user asks about something they may have told you before.

    Args:
        query: What to look for, e.g. "car service centre phone number".
    """
    return as_json(memory.search_notes(query, k=3), empty="No matching notes.")
