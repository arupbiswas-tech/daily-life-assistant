"""End-to-end test of the API + agent loop with a scripted fake LLM (no Groq key needed).

Needs the Chroma service running; see README "Run the tests".
"""

import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["CHROMA_COLLECTION"] = "test_notes"
os.environ.setdefault("CHROMA_HOST", "chroma")

import chromadb
import pytest
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app import main, memory  # noqa: E402
from app.agent import build_agent  # noqa: E402
from app.config import get_settings  # noqa: E402


class ScriptedModel(GenericFakeChatModel):
    """Replies with a fixed script of messages; tool binding is a no-op."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


SCRIPT = [
    # Turn 1: add a task
    call("add_task", {"title": "Pay electricity bill", "due_date": "2026-11-28"}, "c1"),
    AIMessage(content="Added 'Pay electricity bill' for Friday."),
    # Turn 2: save a note
    call("save_note", {"text": "The spare house key is with the neighbour in flat 4B."}, "c2"),
    AIMessage(content="Got it, I'll remember that."),
    # Turn 3: semantic search (different words than the note)
    call("search_notes", {"query": "where is my extra door key"}, "c3"),
    AIMessage(content="Your spare key is with the neighbour in 4B."),
    # Turn 4: a bad date makes the tool raise; the agent must recover
    call("add_task", {"title": "Call mom", "due_date": "next Friday"}, "c4"),
    AIMessage(content="Sorry, I need a date like 2026-12-04."),
    # Turn 5: no tasks match -> must still be a non-empty string (Groq rejects empty content)
    call("list_tasks", {"due_date": "1999-01-01"}, "c5"),
    AIMessage(content="Nothing due that day."),
]


@pytest.fixture(scope="module")
def client():
    agent = build_agent(ScriptedModel(messages=iter(SCRIPT)), InMemorySaver())
    main.get_agent = lambda: agent
    with TestClient(main.app) as c:
        yield c
    # Clean up: drop the test collection from Chroma
    memory.get_collection.cache_clear()
    settings = get_settings()
    chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port).delete_collection(
        settings.chroma_collection
    )


def chat(client, message, thread_id="t1"):
    res = client.post("/api/chat", json={"message": message, "thread_id": thread_id})
    assert res.status_code == 200, res.text
    return res.json()


def test_add_task(client):
    body = chat(client, "Add pay electricity bill for Friday")
    assert body["reply"].startswith("Added")
    assert [s["name"] for s in body["steps"]] == ["add_task"]
    tasks = client.get("/api/tasks").json()
    assert tasks[0]["title"] == "Pay electricity bill"
    assert tasks[0]["due_date"] == "2026-11-28"


def test_toggle_task(client):
    task_id = client.get("/api/tasks").json()[0]["id"]
    assert client.post(f"/api/tasks/{task_id}/toggle").json()["done"] is True
    assert client.post(f"/api/tasks/{task_id}/toggle").json()["done"] is False
    assert client.post("/api/tasks/9999/toggle").status_code == 404


def test_note_saved_in_chroma(client):
    chat(client, "Remember the spare key is with flat 4B")
    notes = client.get("/api/notes").json()
    assert any("4B" in n["text"] for n in notes)


def test_semantic_search_finds_note(client):
    body = chat(client, "Where's my extra key?")
    step = body["steps"][0]
    assert step["name"] == "search_notes"
    assert "4B" in step["result"]


def test_tool_error_is_recovered(client):
    body = chat(client, "Add call mom for next Friday")
    assert body["steps"][0]["result"].startswith("Tool error: ValueError")
    assert "2026-12-04" in body["reply"]


def test_empty_tool_result_is_a_string(client):
    chat(client, "Anything due on 1 Jan 1999?")
    state = main.get_agent().get_state({"configurable": {"thread_id": "t1"}})
    tool_messages = [m for m in state.values["messages"] if m.type == "tool"]
    assert tool_messages[-1].content == "No tasks found."
    assert all(isinstance(m.content, str) and m.content for m in tool_messages)


def test_conversation_memory_kept_per_thread(client):
    state = main.get_agent().get_state({"configurable": {"thread_id": "t1"}})
    human_turns = [m for m in state.values["messages"] if m.type == "human"]
    assert len(human_turns) == 5


def test_week_calendar_maps_weekdays_to_dates():
    from datetime import date

    from app.agent import week_calendar

    cal = week_calendar(date(2026, 11, 27)).splitlines()
    assert cal[0] == "- Friday 2026-11-27 (today)"
    assert cal[1] == "- Saturday 2026-11-28 (tomorrow)"
    assert "- Monday 2026-11-30" in cal
    assert len(cal) == 8
