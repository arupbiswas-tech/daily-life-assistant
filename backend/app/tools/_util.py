"""Helpers shared by tools."""

import json
from typing import Any


def as_json(data: Any, empty: str = "No results.") -> str:
    """Turn a tool result into text for the LLM.

    Tools should always return a non-empty string: LangChain treats a returned
    list as message "content blocks", and an empty list is rejected by the API.
    """
    if data in (None, [], {}, ""):
        return empty
    return json.dumps(data, ensure_ascii=False, default=str)
