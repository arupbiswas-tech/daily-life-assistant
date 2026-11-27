"""Human-in-the-loop: destructive tools pause the agent until the user approves them.

LangChain's HumanInTheLoopMiddleware stops the run (a LangGraph `interrupt`) before these
tools execute. The state is saved by the checkpointer, the UI shows a confirmation card,
and the run continues with the user's decision via POST /api/chat/resume.
"""

from langchain.agents.middleware import HumanInTheLoopMiddleware

from . import db, memory


def _describe_task(tool_call, state, runtime) -> str:
    task = db.find_task(tool_call["args"].get("task_id"))
    if not task:
        return f"Delete task #{tool_call['args'].get('task_id')} (not found)"
    due = f" (due {task['due_date']})" if task["due_date"] else ""
    return f'Delete the task "{task["title"]}"{due}'


def _describe_note(tool_call, state, runtime) -> str:
    note = memory.get_note(tool_call["args"].get("note_id", ""))
    text = note.get("text", "(note not found)")
    return f'Delete the note "{text[:120]}{"…" if len(text) > 120 else ""}"'


def _describe_document(tool_call, state, runtime) -> str:
    return f'Delete the document "{tool_call["args"].get("filename")}" and its search index'


# Tool name -> how to describe it on the confirmation card
CONFIRM_TOOLS = {
    "delete_task": _describe_task,
    "delete_note": _describe_note,
    "delete_document": _describe_document,
}


def confirmation_middleware() -> HumanInTheLoopMiddleware:
    return HumanInTheLoopMiddleware(
        interrupt_on={
            name: {"allowed_decisions": ["approve", "reject"], "description": describe}
            for name, describe in CONFIRM_TOOLS.items()
        }
    )
