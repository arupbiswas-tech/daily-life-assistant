# Daily Life Assistant

[![CI](https://github.com/arupbiswas-tech/daily-life-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/arupbiswas-tech/daily-life-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A personal AI agent for everyday life. Chat in plain language and it manages your to-dos, remembers facts for you, checks the weather, and answers questions about your own documents (warranties, rental agreements, manuals) with page-level citations. It decides on its own which tools to call, and can combine several tools in one answer.

![Daily Life Assistant answering a multi-part question with three tools](docs/screenshot.png)

> *"I'm travelling to London on Monday. Where did I keep my passport, what's due before I leave, and will it rain there?"*
> The agent calls **search_notes**, **list_tasks** and **get_weather**, then combines the results into one answer.

![Answering from an uploaded warranty PDF, with cited pages and the source passage expanded](docs/screenshot-documents.png)

> *"My washing machine is 3 years old and the motor failed. What will I have to pay for?"*
> The agent searches the uploaded warranty PDF and cites the exact pages. Click a source to see the passage it used.

<img src="docs/screenshot-confirm.png" alt="The agent pauses and asks for confirmation before deleting a task" width="600">

> *"Delete the batteries task"* pauses the agent until you decide. The card shows the real task, not just an id.

## Features

- **Tool-using agent:** a LangGraph agent loop on Groq (`openai/gpt-oss-120b`) that plans, calls tools and recovers from tool errors
- **Voice input:** click the mic, speak, click again. **Groq Whisper** (`whisper-large-v3-turbo`) transcribes in under a second, and the text lands in the message box so you can check it before sending
- **Human in the loop:** deleting a task, note or document pauses the agent (a LangGraph `interrupt`) and shows a confirmation card describing exactly what will be removed. Nothing is deleted until you click **Delete**.
- **Chat with your documents (RAG):** upload PDF, TXT or MD files (button or drag & drop). They are split per page, embedded locally and stored in **Chroma**. Answers cite `[file.pdf, p. 2]`, and a **Sources** list shows the exact passages used
- **Live streaming:** replies stream token by token over Server-Sent Events, with tool calls shown live as they run (spinner, then a checkmark), and a Stop button
- **To-do list:** add, list and complete tasks; dates like "Friday" or "tomorrow" are converted to real dates
- **Semantic memory:** notes are stored in the **Chroma** vector database and found by meaning ("bicycle lock" finds "bike lock code")
- **Weather:** current conditions and forecast via Open-Meteo (no API key)
- **Conversation memory:** each chat thread is saved in SQLite and survives restarts
- **Transparent UI:** every reply shows which tools ran, with their inputs and outputs, and the sidebar updates the moment a tool changes your tasks or notes
- **One-command setup:** `docker compose up` starts the frontend, backend and vector database

## Architecture

```mermaid
flowchart LR
    U([User]) --> FE["React + Vite + TS<br/>(nginx)"]
    FE -- "/api" --> BE["FastAPI"]
    BE --> AG["LangGraph agent"]
    AG <--> LLM["Groq LLM<br/>gpt-oss-120b"]
    AG --> T1["Tasks tools"] --> SQL[("SQLite<br/>tasks + chat memory")]
    AG --> T2["Notes tools"] --> VDB[("Chroma<br/>vector DB")]
    AG --> T4["Document search"] --> VDB
    AG --> T3["Weather tool"] --> OM["Open-Meteo API"]
    FE -- "upload PDF" --> BE
    BE -- "extract → chunk → embed" --> VDB
```

| Layer | Tech |
|---|---|
| LLM | Groq (`openai/gpt-oss-120b`, configurable) |
| Speech-to-text | Groq Whisper (`whisper-large-v3-turbo`), browser `MediaRecorder` |
| Agent | LangChain 1.x `create_agent` + LangGraph, with middleware for a dynamic prompt and tool-error handling |
| Backend | FastAPI, Python 3.13, **uv** for dependencies |
| Memory | LangGraph `SqliteSaver` checkpointer (chat), SQLite (tasks, document list), **Chroma** + local `all-MiniLM-L6-v2` embeddings (notes and document chunks) |
| RAG | `pypdf` text extraction, `RecursiveCharacterTextSplitter` (800 chars, 120 overlap), page-level metadata, relevance cutoff |
| Frontend | React 19, Vite, TypeScript, react-markdown |
| Infra | Docker Compose (3 services), nginx, GitHub Actions CI |

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/arupbiswas-tech/daily-life-assistant.git
cd daily-life-assistant
cp .env.example .env        # then set GROQ_API_KEY (and optionally USER_TIMEZONE, USER_CITY)
docker compose up -d --build
```

Open **http://localhost:3000**. API docs are at http://localhost:8001/docs.

The first note or document you add downloads the embedding model (~80 MB) once. It is then cached in a Docker volume.

### Things to try

- "Add 'pay electricity bill' to my tasks for Friday"
- "What's on my list this week?" / "Mark the electricity bill as done"
- "Remember: the car service centre number is 98xxxxxx"
- "What was the number for the car garage?"
- "Will it rain tomorrow? Should I carry an umbrella?"
- "Delete the electricity bill task" (a confirmation card appears; try both **Delete** and **Cancel**)

**Documents:** upload the fictional samples in [`docs/sample-documents/`](docs/sample-documents/) (a washing-machine warranty and a flat rental agreement), then ask:

- "My washing machine is 3 years old and the motor failed. What do I pay for?"
- "If I move out of my flat, how much notice do I give and when do I get my deposit back?"
- "What does my rental agreement say about pets?" (it says nothing, and the agent tells you so)

## Engineering highlights

Problems found and solved while building this:

- **Voice input you can trust.** Browsers record in different formats (Chrome and Firefox use webm/ogg with Opus, Safari uses mp4), so the recorder picks one the browser supports and sends the matching file extension for Whisper to read. The transcript goes into the message box rather than being sent straight away, so a misheard word never turns into a wrong task. Recordings stop automatically after 2 minutes, and near-empty ones are rejected before they reach the API. CI tests the endpoint with a fake Groq client; locally it was tested end to end by feeding generated speech into a fake microphone in the browser.

- **Confirmations that survive real use.** `HumanInTheLoopMiddleware` pauses the graph before any delete tool runs, and the checkpointer keeps the paused run. The UI shows a card, and `POST /api/chat/resume` continues the run with the user's approve or cancel decision, streaming the rest of it. The hard part was a user who ignores the card and types something else. The first version resumed with a rejection, which cost an extra model call that the user never saw, and gpt-oss then retried the same delete twice before answering (14 s, plus a confused, duplicated reply). Now the paused tool calls are closed by writing a "not done" result straight into the saved state (`update_state`), with no model call, and the new message is answered in about 1 s. The cards also describe the real item ("Delete the task "Renew passport" (due 2026-11-27)"), and the prompt tells the model not to ask "are you sure?" in text as well, so you're never asked twice.

- **RAG that searches when it should, and only then.** At first the agent answered "how much notice do I give for my flat?" from general knowledge, even though the rental agreement had been uploaded, because it didn't know the file existed. The system prompt now lists the uploaded documents on every call, so the agent searches them first. Another question made it search four times in a row; the prompt now allows at most one retry with different wording before saying the document doesn't cover it.
- **Retrieval quality.** Every chunk keeps its file name and page number, and each result carries a ready-made citation label (`cite_as`), so the model doesn't have to build one. Results below a measured relevance cutoff (0.2 cosine similarity) are dropped, while the best match is always kept. Re-uploading a file replaces the old version instead of duplicating its chunks.
- **Citations that survive real model output.** gpt-oss sometimes cites as `【file.pdf, p. 2】` or `[ file‑name.pdf, p. 2 ]`, with non-breaking hyphens (U+2011) and narrow spaces. The UI normalizes Unicode, dashes and spacing before matching citations, so the Sources list still finds them.
- **Streaming an agent, not just an LLM.** `POST /api/chat/stream` combines two LangGraph stream modes: `messages` gives the LLM's tokens and `updates` gives each finished tool call. Together they become `token` / `tool_start` / `tool_end` / `done` events. Text the model writes *before* a tool call is a preamble, so it is dropped from the final reply. The browser reads the stream with `fetch` (EventSource only supports GET), and nginx buffering is turned off for that route. The test suite includes a fake LLM that streams like a real provider, so the event order is checked in CI.
- **Reliable dates.** The model once treated "Monday" as tomorrow. LLMs are weak at weekday arithmetic, so the system prompt is rebuilt on every call with a 7-day calendar (via LangChain `dynamic_prompt` middleware), and a unit test covers it.
- **Tools that can't break the conversation.** Groq rejects empty tool results, and LangChain treats a returned list as message content blocks. Every tool now returns a non-empty JSON string, with a regression test.
- **Graceful tool failures.** A `wrap_tool_call` middleware turns tool exceptions into messages the model can read, so a bad input (e.g. "next Friday" as a date) leads to a helpful reply instead of a 500 error.
- **Tests without an API key.** The end-to-end tests run the real agent graph, tools, SQLite and Chroma, with a scripted fake LLM in place of Groq. They are fast, free and deterministic, and run in CI.
- **Portable runtime.** Windows Smart App Control blocked a native dependency (`xxhash`) of LangGraph. Running the stack in Linux containers solves this, and lets anyone run it with one command.

## Project structure

```
├── docker-compose.yml          # chroma + backend + frontend
├── .github/workflows/ci.yml    # lint, tests, frontend build, Docker build
├── backend/
│   ├── Dockerfile              # uv-based image
│   ├── pyproject.toml, uv.lock
│   ├── app/
│   │   ├── main.py             # FastAPI routes: chat (+ stream), tasks, notes, documents
│   │   ├── agent.py            # agent, dynamic prompt, error middleware, memory
│   │   ├── confirmations.py    # which tools need approval, and how each is described
│   │   ├── documents.py        # RAG: extract, chunk, embed, search, delete
│   │   ├── transcription.py    # voice input: Groq Whisper speech-to-text
│   │   ├── config.py           # settings from environment variables
│   │   ├── db.py               # SQLite tasks + document list
│   │   ├── memory.py           # Chroma collections, notes
│   │   └── tools/              # tasks, notes, documents, weather
│   └── tests/test_agent.py     # end-to-end tests with a fake LLM (builds its own test PDF)
├── docs/sample-documents/      # fictional PDFs to try document Q&A
└── frontend/
    ├── Dockerfile, nginx.conf  # Vite build served by nginx, /api proxied
    └── src/                    # App.tsx, api.ts (typed client), useVoiceInput.ts, components/
```

## Development

**Frontend with hot reload** (backend in Docker):

```bash
docker compose up -d chroma backend
cd frontend && npm install && npm run dev     # http://localhost:5173
```

**Backend checks** (needs [uv](https://docs.astral.sh/uv/)):

```bash
# from the repository root
(cd backend && uv run ruff check . && uv run ruff format --check .)
docker compose up -d chroma
docker compose run --rm -v ./backend/tests:/app/tests backend uv run --no-sync --with pytest pytest -q
```

**Add a tool:** write a `@tool` function in `backend/app/tools/` (its docstring is what the model reads), add it to `ALL_TOOLS`, then run `docker compose up -d --build backend`.

**Change the model:** set `GROQ_MODEL` in `.env`. If you get `model_not_found`, list the models your key can use:

```bash
curl -H "Authorization: Bearer $GROQ_API_KEY" https://api.groq.com/openai/v1/models
```

**Ports:** the app uses `3000` (frontend) and `8001` (API). Change `FRONTEND_PORT` / `BACKEND_PORT` in `.env` if they're taken.

## Roadmap

- [x] Stream replies token by token (Server-Sent Events)
- [x] Chat with your documents: PDF upload to Chroma, with citations
- [ ] OCR for scanned PDFs
- [x] Ask for confirmation before destructive actions (LangGraph `interrupt`)
- [x] Voice input with Groq Whisper
- [ ] Daily morning briefing (tasks + weather + news)
- [ ] Tracing with LangSmith and a tool-selection eval set
- [ ] Live demo deployment

## Author

**Arup Biswas**, AI Engineer
[GitHub](https://github.com/arupbiswas-tech) · [LinkedIn](https://www.linkedin.com/in/arup-biswas-ai-engineer/)

If you find this useful, a ⭐ on the repo is appreciated.

## License

[MIT](LICENSE)
