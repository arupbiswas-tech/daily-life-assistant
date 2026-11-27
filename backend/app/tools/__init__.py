"""All tools the agent can use. Add new tools here."""

from .notes import save_note, search_notes
from .tasks import add_task, complete_task, list_tasks
from .weather import get_weather

ALL_TOOLS = [
    add_task,
    list_tasks,
    complete_task,
    save_note,
    search_notes,
    get_weather,
]
