"""End-to-end test of the API + agent loop with a scripted fake LLM (no Groq key needed).

Needs the Chroma service running; see README "Run the tests".
"""

import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["CHROMA_COLLECTION"] = "test_notes"
os.environ.setdefault("CHROMA_HOST", "chroma")

import json

import chromadb
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import PrivateAttr

from app import main, memory
from app.agent import build_agent
from app.config import get_settings


class ScriptedModel(BaseChatModel):
    """A fake LLM that replies with a fixed script of messages, in order.

    Supports both invoke() and streaming: text is streamed word by word and
    tool calls as tool-call chunks, like a real provider. Tool binding is a no-op.
    """

    responses: list[AIMessage]
    _next_index: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _next(self) -> AIMessage:
        message = self.responses[self._next_index]
        self._next_index += 1
        return message

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        message = self._next()
        words = message.content.split(" ") if message.content else []
        for i, word in enumerate(words):
            text = word if i == len(words) - 1 else word + " "
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))
        if message.tool_calls:
            chunks = [
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(message.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks))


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
    # Turn 6 (streamed): a short preamble, a tool call, then the streamed answer
    AIMessage(
        content="Let me check.",
        tool_calls=[{"name": "list_tasks", "args": {}, "id": "c6"}],
    ),
    AIMessage(content="You have one task: Pay electricity bill."),
]


@pytest.fixture(scope="module")
def client():
    agent = build_agent(ScriptedModel(responses=SCRIPT), InMemorySaver())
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


def stream_events(client, message, thread_id="t1") -> list[dict]:
    with client.stream(
        "POST", "/api/chat/stream", json={"message": message, "thread_id": thread_id}
    ) as res:
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        body = "".join(res.iter_text())
    return [json.loads(block[len("data: ") :]) for block in body.split("\n\n") if block]


def test_stream_sends_tools_then_tokens_then_done(client):
    events = stream_events(client, "What's on my list?")
    types = [e["type"] for e in events]

    # The order the UI relies on
    assert types.index("tool_start") < types.index("tool_end") < types.index("done")
    assert types[-1] == "done"
    assert "error" not in types

    start = next(e for e in events if e["type"] == "tool_start")
    end = next(e for e in events if e["type"] == "tool_end")
    assert start["name"] == end["name"] == "list_tasks"
    assert start["id"] == end["id"] == "c6"
    assert "Pay electricity bill" in end["result"]

    # Tokens after the tool call make up the final reply; the preamble is not part of it
    answer_tokens = [e["text"] for e in events[types.index("tool_end") :] if e["type"] == "token"]
    assert len(answer_tokens) > 1  # really streamed, not sent in one piece
    done = events[-1]
    assert "".join(answer_tokens) == done["reply"] == "You have one task: Pay electricity bill."
    assert done["thread_id"] == "t1"


def test_conversation_memory_kept_per_thread(client):
    state = main.get_agent().get_state({"configurable": {"thread_id": "t1"}})
    human_turns = [m for m in state.values["messages"] if m.type == "human"]
    assert len(human_turns) == 6


def test_week_calendar_maps_weekdays_to_dates():
    from datetime import date

    from app.agent import week_calendar

    cal = week_calendar(date(2026, 11, 27)).splitlines()
    assert cal[0] == "- Friday 2026-11-27 (today)"
    assert cal[1] == "- Saturday 2026-11-28 (tomorrow)"
    assert "- Monday 2026-11-30" in cal
    assert len(cal) == 8
