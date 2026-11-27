"""To-do list tools."""

from datetime import date

from langchain_core.tools import tool

from .. import db
from ._util import as_json


@tool
def add_task(title: str, due_date: str | None = None) -> str:
    """Add a task to the user's to-do list.

    Args:
        title: Short description of the task, e.g. "Pay electricity bill".
        due_date: Optional due date in YYYY-MM-DD format. Work out relative dates
            ("tomorrow", "Friday") from today's date in the system prompt.
    """
    if due_date:
        date.fromisoformat(due_date)  # raises if not YYYY-MM-DD; the agent sees the error
    return as_json(db.add_task(title.strip(), due_date))


@tool
def list_tasks(include_done: bool = False, due_date: str | None = None) -> str:
    """List the user's tasks.

    Args:
        include_done: Also include tasks already completed.
        due_date: Only tasks due on this date (YYYY-MM-DD). Leave empty for all tasks.
    """
    tasks = db.list_tasks(include_done=include_done, due_date=due_date)
    return as_json(tasks, empty="No tasks found.")


@tool
def delete_task(task_id: int) -> str:
    """Permanently delete a task (use complete_task for tasks that are done).
    The user is asked to confirm in the app before it runs; don't ask in text first.

    Args:
        task_id: The id of the task to delete. Call list_tasks first if you don't know it.
    """
    if db.delete_task(task_id):
        return f"Deleted task {task_id}."
    return f"No task with id {task_id}."


@tool
def complete_task(task_id: int) -> str:
    """Mark a task as done. Call list_tasks first if you don't know the task's id.

    Args:
        task_id: The id of the task to mark as done.
    """
    return as_json(db.set_task_done(task_id, True), empty=f"No task with id {task_id}.")
