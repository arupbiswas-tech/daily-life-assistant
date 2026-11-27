"""All tools the agent can use. Add new tools here."""

from .documents import list_documents, search_documents
from .notes import save_note, search_notes
from .tasks import add_task, complete_task, list_tasks
from .weather import get_weather

ALL_TOOLS = [
    add_task,
    list_tasks,
    complete_task,
    save_note,
    search_notes,
    search_documents,
    list_documents,
    get_weather,
]
