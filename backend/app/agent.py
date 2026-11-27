"""The LangGraph agent: Groq LLM + tools + persistent conversation memory."""

import sqlite3
from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt, wrap_tool_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver

from .config import get_settings
from .tools import ALL_TOOLS

SYSTEM_PROMPT = """You are a friendly, practical personal assistant that helps with day-to-day life.

Current date and time: {now} ({timezone}).
{city_line}

Calendar for the next 7 days (use it to turn weekday names into dates; don't calculate):
{week}

How to work:
- Use your tools for tasks, notes and weather instead of guessing.
- Convert relative dates ("tomorrow", "on Monday") to YYYY-MM-DD with the calendar above.
- When the user shares a fact worth remembering, save it with save_note.
- When the user asks about something they told you before, call search_notes first.
- Keep answers short and clear. Use bullet lists for several items.
- If a tool returns an error, explain the problem simply and suggest what to do."""


@dynamic_prompt
def personal_prompt(request: ModelRequest) -> str:
    """Rebuilds the system prompt on every model call, so the date is always current."""
    s = get_settings()
    now = datetime.now(ZoneInfo(s.user_timezone))
    city_line = (
        f"The user lives in {s.user_city}. Use it for weather unless they name another place."
        if s.user_city
        else ""
    )
    return SYSTEM_PROMPT.format(
        now=now.strftime("%A, %d %B %Y, %H:%M"),
        timezone=s.user_timezone,
        city_line=city_line,
        week=week_calendar(now.date()),
    )


def week_calendar(today: date) -> str:
    """Lines like '- Friday 2026-11-27 (today)'. LLMs are unreliable at weekday arithmetic."""
    labels = {0: " (today)", 1: " (tomorrow)"}
    days = (today + timedelta(days=offset) for offset in range(8))
    return "\n".join(
        f"- {d.strftime('%A')} {d.isoformat()}{labels.get(i, '')}" for i, d in enumerate(days)
    )


@wrap_tool_call
def tool_errors_to_messages(request, handler):
    """If a tool raises, hand the error to the model instead of crashing the request."""
    try:
        return handler(request)
    except Exception as exc:  # noqa: BLE001 - the model decides how to recover
        return ToolMessage(
            content=f"Tool error: {type(exc).__name__}: {exc}",
            tool_call_id=request.tool_call["id"],
            status="error",
        )


def build_agent(model: BaseChatModel, checkpointer=None):
    """Wire a chat model to the tools and middleware. Tests pass a fake model here."""
    return create_agent(
        model,
        tools=ALL_TOOLS,
        middleware=[personal_prompt, tool_errors_to_messages],
        checkpointer=checkpointer,
    )


@lru_cache
def get_agent():
    s = get_settings()
    if not s.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")

    model = ChatGroq(
        model_name=s.groq_model,
        temperature=s.groq_temperature,
        groq_api_key=s.groq_api_key,
        max_retries=2,
    )

    # Conversation history is saved per thread_id in SQLite, so it survives restarts.
    s.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(s.data_dir / "checkpoints.db", check_same_thread=False)
    return build_agent(model, SqliteSaver(conn))
