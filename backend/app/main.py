"""FastAPI server: the HTTP API the React frontend talks to."""

import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from groq import APIError as GroqAPIError
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from . import db, documents, memory, transcription
from .agent import get_agent
from .config import get_settings

log = logging.getLogger("assistant")
settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="Daily Life Assistant", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None


class ToolStep(BaseModel):
    name: str
    args: dict
    result: str


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    steps: list[ToolStep]
    confirm: list[dict] = []  # actions waiting for the user's approval, if any


class ResumeRequest(BaseModel):
    thread_id: str
    approve: bool


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model": settings.groq_model}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    thread_id = req.thread_id or str(uuid.uuid4())
    try:
        agent = get_agent()
        _cancel_pending_confirmation(agent, thread_id)
        result = agent.invoke({"messages": [HumanMessage(req.message)]}, config=_config(thread_id))
    except RuntimeError as exc:  # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Agent failed")
        raise HTTPException(status_code=502, detail=f"Agent error: {exc}") from exc

    # Only look at messages produced for this turn (after the last user message).
    messages = result["messages"]
    last_user = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    turn = messages[last_user + 1 :]

    results = {m.tool_call_id: m.content for m in turn if isinstance(m, ToolMessage)}
    steps = [
        ToolStep(
            name=call["name"],
            args=call["args"],
            result=_short(results.get(call["id"], "")),
        )
        for m in turn
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]
    reply = next((m.text for m in reversed(turn) if isinstance(m, AIMessage) and m.text), "")
    confirm = [a for i in result.get("__interrupt__", ()) for a in i.value["action_requests"]]
    return ChatResponse(thread_id=thread_id, reply=reply, steps=steps, confirm=confirm)


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Same as /api/chat, but streams Server-Sent Events while the agent works.

    Each event is `data: {json}` with a `type` field:
      token      {"text"}                    a piece of the reply as the model writes it
      tool_start {"id", "name", "args"}      the agent decided to call a tool
      tool_end   {"id", "name", "result", "sources"}   the tool finished
      confirm    {"actions": [{"name", "args", "description"}]}
                                             paused: the user must approve these actions
                                             (answer with POST /api/chat/resume)
      done       {"thread_id", "reply", "awaiting_confirmation"}
      error      {"message"}
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    agent = _agent_or_500()  # fail fast (e.g. missing API key) with a normal HTTP error

    def events() -> Iterator[str]:
        try:
            _cancel_pending_confirmation(agent, thread_id)
        except Exception as exc:
            log.exception("Could not cancel a pending confirmation")
            yield _sse("error", message=f"Agent error: {exc}")
            return
        yield from _stream_run(agent, {"messages": [HumanMessage(req.message)]}, thread_id)

    return _sse_response(events())


@app.post("/api/chat/resume")
def chat_resume(req: ResumeRequest) -> StreamingResponse:
    """Answer a confirmation request (approve or cancel), then stream the rest of the run."""
    agent = _agent_or_500()
    pending = _pending_actions(agent, req.thread_id)
    if not pending:
        raise HTTPException(status_code=409, detail="Nothing is waiting for confirmation.")
    decision = (
        {"type": "approve"}
        if req.approve
        else {"type": "reject", "message": "The user clicked Cancel, so this was not done."}
    )
    command = Command(resume={"decisions": [decision] * len(pending)})
    return _sse_response(_stream_run(agent, command, req.thread_id))


def _stream_run(agent, graph_input, thread_id: str) -> Iterator[str]:
    """Run the agent and turn its progress into SSE events (shared by chat and resume)."""
    reply = ""  # text written since the last tool call = the final answer
    awaiting = False
    try:
        for mode, data in agent.stream(
            graph_input,
            config=_config(thread_id),
            # "messages": LLM tokens as they arrive; "updates": each node's finished output
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                if text := _token_text(*data):
                    reply += text
                    yield _sse("token", text=text)
                continue
            for event in _tool_events(data):
                if event["type"] == "tool_start":
                    reply = ""  # text before a tool call isn't the final answer
                if event["type"] == "confirm":
                    awaiting = True
                yield _sse(**event)
        yield _sse("done", thread_id=thread_id, reply=reply.strip(), awaiting_confirmation=awaiting)
    except Exception as exc:
        log.exception("Agent failed while streaming")
        yield _sse("error", message=f"Agent error: {exc}")


def _pending_actions(agent, thread_id: str) -> list[dict]:
    """Actions in this conversation that are paused, waiting for the user's decision."""
    state = agent.get_state(_config(thread_id))
    return [a for i in state.interrupts for a in i.value["action_requests"]]


def _cancel_pending_confirmation(agent, thread_id: str) -> None:
    """If the user writes a new message instead of answering a confirmation, cancel it.

    The paused tool calls get a "not done" result written straight into the saved state.
    That closes them without a model call. (Resuming with a rejection would make the model
    answer the rejection first, and in testing it then tried the same delete again.)
    """
    config = _config(thread_id)
    state = agent.get_state(config)
    if not state.interrupts:
        return
    messages = state.values["messages"]
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    last_ai = next(m for m in reversed(messages) if isinstance(m, AIMessage))
    cancelled = [
        ToolMessage(
            content="Not done: the user sent a new message instead of confirming.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )
        for call in last_ai.tool_calls
        if call["id"] not in answered
    ]
    agent.update_state(config, {"messages": cancelled}, as_node="tools")


def _agent_or_500():
    try:
        return get_agent()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _sse_response(events: Iterator[str]) -> StreamingResponse:
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        # X-Accel-Buffering tells nginx to pass events through immediately
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/tasks")
def get_tasks(include_done: bool = True) -> list[dict]:
    return db.list_tasks(include_done=include_done)


@app.post("/api/tasks/{task_id}/toggle")
def toggle_task(task_id: int) -> dict:
    current = next((t for t in db.list_tasks(include_done=True) if t["id"] == task_id), None)
    if not current:
        raise HTTPException(status_code=404, detail="Task not found")
    return db.set_task_done(task_id, not current["done"])


@app.get("/api/notes")
def get_notes() -> list[dict]:
    try:
        return memory.recent_notes()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Chroma unavailable: {exc}") from exc


@app.get("/api/documents")
def get_documents() -> list[dict]:
    return db.list_documents()


@app.post("/api/documents", status_code=201)
def upload_document(file: UploadFile) -> dict:
    """Upload a PDF, TXT or MD file; it is split, embedded and stored in Chroma."""
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)  # read one byte past the limit to detect big files
    try:
        return documents.ingest(file.filename or "document", data)
    except documents.DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/transcribe")
def transcribe_audio(file: UploadFile) -> dict:
    """Voice input: speech in, text out (Groq Whisper). The UI puts the text in the input box."""
    limit = settings.max_audio_mb * 1024 * 1024
    audio = file.file.read(limit + 1)
    try:
        return {"text": transcription.transcribe(file.filename or "recording.webm", audio)}
    except transcription.TranscriptionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:  # missing API key
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except GroqAPIError as exc:
        log.exception("Transcription failed")
        raise HTTPException(status_code=502, detail=f"Transcription failed: {exc}") from exc


@app.delete("/api/documents/{doc_id}", status_code=204)
def remove_document(doc_id: str) -> None:
    if not documents.delete(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")


def _token_text(chunk, metadata: dict) -> str:
    """Text of an LLM token from the agent's model node ('' for anything else)."""
    if isinstance(chunk, AIMessageChunk) and metadata.get("langgraph_node") == "model":
        return chunk.text
    return ""


def _tool_events(update: dict) -> Iterator[dict]:
    """Turn a graph-node update into tool_start / tool_end / confirm events."""
    for node, node_update in update.items():
        if node == "__interrupt__":  # the run paused for human approval
            actions = [a for i in node_update for a in i.value["action_requests"]]
            yield {"type": "confirm", "actions": actions}
            continue
        if not isinstance(node_update, dict):
            continue
        for msg in node_update.get("messages", []):
            if node == "model" and isinstance(msg, AIMessage):
                for call in msg.tool_calls:
                    yield {
                        "type": "tool_start",
                        "id": call["id"],
                        "name": call["name"],
                        "args": call["args"],
                    }
            # Tool results come from the tools node, or from the confirmation
            # middleware when the user cancels an action
            elif isinstance(msg, ToolMessage):
                yield {
                    "type": "tool_end",
                    "id": msg.tool_call_id,
                    "name": msg.name or "",
                    "result": _short(msg.content),
                    "sources": _sources(msg),
                }


def _sources(msg: ToolMessage) -> list[dict]:
    """Document passages a search_documents call found, for the UI's 'Sources' list."""
    if msg.name != "search_documents" or not isinstance(msg.content, str):
        return []
    try:
        results = json.loads(msg.content)
    except json.JSONDecodeError:  # e.g. "No documents uploaded yet"
        return []
    return [
        {"cite_as": r["cite_as"], "text": r["text"][:400]}
        for r in results
        if isinstance(r, dict) and "cite_as" in r
    ]


def _sse(type: str, **payload) -> str:
    """Format one Server-Sent Event. `type` matches the event dicts, so `_sse(**event)` works."""
    return f"data: {json.dumps({'type': type, **payload}, ensure_ascii=False)}\n\n"


def _short(content, limit: int = 500) -> str:
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    return text if len(text) <= limit else text[:limit] + "…"
