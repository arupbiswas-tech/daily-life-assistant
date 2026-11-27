"""FastAPI server: the HTTP API the React frontend talks to."""

import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from . import db, memory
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


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model": settings.groq_model}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    thread_id = req.thread_id or str(uuid.uuid4())
    try:
        agent = get_agent()
        result = agent.invoke(
            {"messages": [HumanMessage(req.message)]},
            config={"configurable": {"thread_id": thread_id}},
        )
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
    return ChatResponse(thread_id=thread_id, reply=reply, steps=steps)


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


def _short(content, limit: int = 500) -> str:
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    return text if len(text) <= limit else text[:limit] + "…"
