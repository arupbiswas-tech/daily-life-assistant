"""All tools the agent can use. Add new tools here."""

from .documents import delete_document, list_documents, search_documents
from .notes import delete_note, save_note, search_notes
from .tasks import add_task, complete_task, delete_task, list_tasks
from .weather import get_weather

ALL_TOOLS = [
    add_task,
    list_tasks,
    complete_task,
    delete_task,
    save_note,
    search_notes,
    delete_note,
    search_documents,
    list_documents,
    delete_document,
    get_weather,
]
