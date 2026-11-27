"""End-to-end test of the API + agent loop with a scripted fake LLM (no Groq key needed).

Needs the Chroma service running; see README "Run the tests".
"""

import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["CHROMA_COLLECTION"] = "test_notes"
os.environ["CHROMA_DOCUMENTS_COLLECTION"] = "test_documents"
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

from app import documents, main, memory
from app.agent import build_agent
from app.config import get_settings


def make_pdf(pages: list[str]) -> bytes:
    """Build a small, valid text PDF (one string per page) without extra dependencies."""

    def escape(line: str) -> str:
        return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    page_ids = [4 + 2 * i for i in range(len(pages))]
    objects = {
        1: "<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] "
        f"/Count {len(pages)} >>",
        3: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for page_id, text in zip(page_ids, pages, strict=True):
        lines = " ".join(f"({escape(line)}) Tj T*" for line in text.split("\n"))
        stream = f"BT /F1 11 Tf 14 TL 50 750 Td {lines} ET"
        objects[page_id] = (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>"
        )
        objects[page_id + 1] = f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"

    out, offsets = b"%PDF-1.4\n", {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n{objects[number]}\nendobj\n".encode()
    xref_at, size = len(out), max(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offsets[n]:010d} 00000 n \n" for n in range(1, size)).encode()
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    return out


WARRANTY_PDF = make_pdf(
    [
        "Nimbus NX-14 laptop - user guide.\nKeep this booklet with your receipt.",
        "Warranty period: 2 years from the date of purchase.\n"
        "The battery is covered for 12 months.",
    ]
)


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
    # Turn 7 (streamed): answer from an uploaded document, with a citation
    call("search_documents", {"query": "how long is the laptop warranty"}, "c7"),
    AIMessage(content="Your laptop has a 2-year warranty [warranty.pdf, p. 2]."),
    # Turn 8: a delete pauses for confirmation; the user approves
    call("delete_task", {"task_id": 1}, "c8"),
    AIMessage(content="Deleted the electricity bill task."),
    # Turn 9: the user cancels a delete
    call("delete_document", {"filename": "warranty.pdf"}, "c9"),
    AIMessage(content="OK, I kept warranty.pdf."),
    # Turn 10: a delete is pending, but the user sends a new message instead (turn 11).
    # The pending delete is closed without a model call, so the next reply is for turn 11.
    call("delete_document", {"filename": "warranty.pdf"}, "c10"),
    AIMessage(content="Hello again!"),
]


@pytest.fixture(scope="module")
def client():
    agent = build_agent(ScriptedModel(responses=SCRIPT), InMemorySaver())
    main.get_agent = lambda: agent
    with TestClient(main.app) as c:
        yield c
    # Clean up: drop the test collections from Chroma
    memory.chroma_collection.cache_clear()
    settings = get_settings()
    chroma = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    for name in (settings.chroma_collection, settings.chroma_documents_collection):
        if name in [c.name for c in chroma.list_collections()]:
            chroma.delete_collection(name)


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


def upload(client, filename: str, data: bytes):
    return client.post("/api/documents", files={"file": (filename, data)})


def test_upload_pdf_splits_pages_and_finds_the_right_one(client):
    res = upload(client, "warranty.pdf", WARRANTY_PDF)
    assert res.status_code == 201, res.text
    doc = res.json()
    assert doc["filename"] == "warranty.pdf"
    assert doc["pages"] == 2
    assert doc["chunks"] == 2

    results = documents.search("how many years of warranty coverage do I get")
    assert results[0]["cite_as"] == "warranty.pdf, p. 2"
    assert "2 years" in results[0]["text"]


def test_text_files_are_cited_without_page_numbers(client):
    res = upload(client, "wifi.md", b"# Home network\nThe guest Wi-Fi is called Nimbus-Guest.")
    assert res.status_code == 201
    hit = documents.search("guest wifi network name")[0]
    assert hit["cite_as"] == "wifi.md"


def test_reupload_replaces_the_old_version(client):
    first = upload(client, "wifi.md", b"The guest Wi-Fi is called Old-Name.").json()
    second = upload(client, "wifi.md", b"The guest Wi-Fi is called New-Name.").json()
    names = [d["filename"] for d in client.get("/api/documents").json()]
    assert names.count("wifi.md") == 1
    assert first["id"] != second["id"]
    texts = [r["text"] for r in documents.search("guest wifi name") if r["filename"] == "wifi.md"]
    assert texts == ["The guest Wi-Fi is called New-Name."]


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("virus.exe", b"MZ...", "Unsupported file type"),
        ("empty.txt", b"   \n  ", "No text found"),
        ("broken.pdf", b"not really a pdf", "Could not read this PDF"),
    ],
)
def test_bad_uploads_get_a_clear_error(client, filename, data, message):
    res = upload(client, filename, data)
    assert res.status_code == 400
    assert message in res.json()["detail"]


def test_stream_includes_sources_for_document_answers(client):
    events = stream_events(client, "How long is my laptop warranty?")
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["name"] == "search_documents"
    assert end["sources"][0]["cite_as"] == "warranty.pdf, p. 2"
    assert "[warranty.pdf, p. 2]" in events[-1]["reply"]


def test_delete_document_removes_its_chunks(client):
    doc_id = next(
        d["id"] for d in client.get("/api/documents").json() if d["filename"] == "wifi.md"
    )
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert all(r["filename"] != "wifi.md" for r in documents.search("guest wifi name"))
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404


def resume_events(client, approve: bool, thread_id="t1") -> list[dict]:
    with client.stream(
        "POST", "/api/chat/resume", json={"thread_id": thread_id, "approve": approve}
    ) as res:
        assert res.status_code == 200, res.read()
        body = "".join(res.iter_text())
    return [json.loads(block[len("data: ") :]) for block in body.split("\n\n") if block]


def task_titles(client) -> list[str]:
    return [t["title"] for t in client.get("/api/tasks").json()]


def document_names(client) -> list[str]:
    return [d["filename"] for d in client.get("/api/documents").json()]


def test_delete_pauses_for_confirmation_then_runs_when_approved(client):
    events = stream_events(client, "Delete the electricity bill task")
    confirm = next(e for e in events if e["type"] == "confirm")
    assert confirm["actions"][0]["name"] == "delete_task"
    # The card shows the real task, not just an id
    assert confirm["actions"][0]["description"] == (
        'Delete the task "Pay electricity bill" (due 2026-11-28)'
    )
    assert events[-1]["type"] == "done" and events[-1]["awaiting_confirmation"] is True
    assert not any(e["type"] == "tool_end" for e in events)  # nothing ran yet
    assert "Pay electricity bill" in task_titles(client)

    events = resume_events(client, approve=True)
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["name"] == "delete_task" and end["result"] == "Deleted task 1."
    assert events[-1]["reply"] == "Deleted the electricity bill task."
    assert events[-1]["awaiting_confirmation"] is False
    assert "Pay electricity bill" not in task_titles(client)


def test_cancelled_delete_does_not_run(client):
    events = stream_events(client, "Delete my warranty document")
    assert next(e for e in events if e["type"] == "confirm")["actions"][0]["description"] == (
        'Delete the document "warranty.pdf" and its search index'
    )

    events = resume_events(client, approve=False)
    end = next(e for e in events if e["type"] == "tool_end")
    assert "not done" in end["result"]
    assert events[-1]["reply"] == "OK, I kept warranty.pdf."
    assert "warranty.pdf" in document_names(client)


def test_new_message_cancels_a_pending_confirmation(client):
    stream_events(client, "Delete my warranty document")
    assert main._pending_actions(main.get_agent(), "t1")

    body = chat(client, "Actually, never mind. Hi!")
    assert body["reply"] == "Hello again!"
    assert not main._pending_actions(main.get_agent(), "t1")
    assert "warranty.pdf" in document_names(client)

    # The paused call was closed with a "not done" result, right before the new message
    messages = main.get_agent().get_state({"configurable": {"thread_id": "t1"}}).values["messages"]
    closed = next(m for m in messages if m.type == "tool" and m.tool_call_id == "c10")
    assert closed.content.startswith("Not done")
    assert messages[messages.index(closed) + 1].content == "Actually, never mind. Hi!"


def test_resume_without_pending_confirmation_is_rejected(client):
    res = client.post("/api/chat/resume", json={"thread_id": "t1", "approve": True})
    assert res.status_code == 409


def test_note_confirmation_shows_the_note_text(client):
    from app.confirmations import CONFIRM_TOOLS

    note = memory.save_note("The gym locker code is 1234.")
    describe = CONFIRM_TOOLS["delete_note"]
    assert describe({"args": {"note_id": note["id"]}}, None, None) == (
        'Delete the note "The gym locker code is 1234."'
    )
    assert memory.delete_note(note["id"]) is True
    assert memory.delete_note(note["id"]) is False


class FakeWhisper:
    """Stands in for the Groq client: records the request, returns a fixed transcript."""

    def __init__(self, text: str):
        self.text, self.calls = text, []
        self.audio = self.transcriptions = self  # client.audio.transcriptions.create(...)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return type("Transcription", (), {"text": self.text})()


def transcribe(client, monkeypatch, text: str, filename="note.webm", audio=b"\x1a" * 5000):
    from app import transcription

    fake = FakeWhisper(text)
    monkeypatch.setattr(transcription, "client", lambda: fake)
    res = client.post("/api/transcribe", files={"file": (filename, audio, "audio/webm")})
    return res, fake


def test_transcribe_returns_the_text(client, monkeypatch):
    res, fake = transcribe(client, monkeypatch, "  Add buy milk to my tasks for tomorrow. ")
    assert res.status_code == 200
    assert res.json() == {"text": "Add buy milk to my tasks for tomorrow."}
    sent = fake.calls[0]
    assert sent["model"] == "whisper-large-v3-turbo"
    assert sent["file"] == ("note.webm", b"\x1a" * 5000)  # name kept so Groq knows the format


@pytest.mark.parametrize(
    ("filename", "audio", "text", "message"),
    [
        ("note.exe", b"\x1a" * 5000, "hi", "Unsupported audio format"),
        ("note.webm", b"\x1a" * 10, "hi", "The recording is empty"),
        ("note.webm", b"\x1a" * 5000, "   ", "Couldn't hear any words"),
    ],
)
def test_bad_recordings_get_a_clear_error(client, monkeypatch, filename, audio, text, message):
    res, _ = transcribe(client, monkeypatch, text, filename=filename, audio=audio)
    assert res.status_code == 400
    assert message in res.json()["detail"]


def test_conversation_memory_kept_per_thread(client):
    state = main.get_agent().get_state({"configurable": {"thread_id": "t1"}})
    human_turns = [m for m in state.values["messages"] if m.type == "human"]
    assert len(human_turns) == 11


def test_week_calendar_maps_weekdays_to_dates():
    from datetime import date

    from app.agent import week_calendar

    cal = week_calendar(date(2026, 11, 27)).splitlines()
    assert cal[0] == "- Friday 2026-11-27 (today)"
    assert cal[1] == "- Saturday 2026-11-28 (tomorrow)"
    assert "- Monday 2026-11-30" in cal
    assert len(cal) == 8
