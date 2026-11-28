# Daily Life Assistant

[![CI](https://github.com/arupbiswas-tech/daily-life-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/arupbiswas-tech/daily-life-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![Chroma](https://img.shields.io/badge/Vector_DB-Chroma-FF6446)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A personal AI agent for everyday life. Type or speak in plain language and it manages your to-dos, remembers facts for you, checks the weather, and answers questions about your own documents (warranties, rental agreements, manuals) with page-level citations. It decides on its own which tools to call, combines several in one answer, streams its work live, and asks before deleting anything.

![Daily Life Assistant answering a question with a document search, a new task and a weather check](docs/screenshot.png)

> *"I want to move out of my flat. How much notice do I need to give? Add a task to send the notice on Monday, and tell me if it will rain that day."*
> One message, three kinds of tool: the agent searches the uploaded rental agreement (and cites the page), adds the task with the right date, and checks Monday's forecast.

<table>
  <tr>
    <td width="50%"><img src="docs/screenshot-documents.png" alt="Answer from an uploaded warranty PDF with cited pages and the source passage expanded"></td>
    <td width="50%"><img src="docs/screenshot-confirm.png" alt="The agent pauses and asks for confirmation before deleting a task"></td>
  </tr>
  <tr>
    <td><b>Chat with your documents:</b> answers cite the exact page, and each source opens to the passage used.</td>
    <td><b>Human in the loop:</b> a delete pauses the agent until you click <b>Delete</b> or <b>Cancel</b>.</td>
  </tr>
</table>

> **New to AI agents?** Follow the [beginner's step-by-step tutorial](docs/tutorial.html) ([download it](https://raw.githubusercontent.com/arupbiswas-tech/daily-life-assistant/main/docs/tutorial.html) and open it in your browser). It builds this whole app from an empty folder and explains every file, covering tool calling, LangChain, LangGraph, RAG with Chroma, FastAPI streaming, React, Dockerfiles and Docker Compose.

## Features

**Agent**
- **Tool-using agent:** a LangGraph agent loop on Groq (`openai/gpt-oss-120b`) that plans, calls tools (several per answer if needed) and recovers from tool errors
- **Human in the loop:** deleting a task, note or document pauses the agent (a LangGraph `interrupt`) and shows a card describing exactly what will be removed. Nothing is deleted until you approve.
- **Knows the date:** the system prompt is rebuilt on every call with today's date, a 7-day calendar, your city and the list of your uploaded documents

**Your information**
- **To-do list:** add, list, complete and delete tasks; "Friday" or "tomorrow" become real dates
- **Semantic notes:** facts you share are stored in the **Chroma** vector database and found by meaning ("bicycle lock" finds "bike lock code")
- **Chat with your documents (RAG):** upload PDF, TXT or MD files (button or drag & drop). They're split by page, embedded locally and stored in Chroma; answers cite `[file.pdf, p. 2]`
- **Weather:** current conditions and forecast via Open-Meteo (no API key)
- **Conversation memory:** every chat thread is saved in SQLite and survives restarts

**Interface**
- **Live streaming:** replies stream token by token over Server-Sent Events; tool calls show live (spinner, then ✓); a Stop button cancels
- **Voice input:** click the mic and speak. **Groq Whisper** transcribes in under a second, and the text goes into the message box so you can check it before sending
- **Transparent:** every reply can expand to show each tool's inputs and outputs; the sidebar updates the moment a tool changes your tasks, notes or documents
- **One-command setup:** `docker compose up` starts the frontend, backend and vector database

## Architecture

```mermaid
flowchart LR
    U([User]) -- "type or speak" --> FE["React + Vite + TS<br/>(nginx)"]
    FE -- "/api (SSE stream)" --> BE["FastAPI"]
    FE -- "audio" --> BE
    BE -- "speech-to-text" --> STT["Groq Whisper"]
    BE --> AG["LangGraph agent"]
    AG <--> LLM["Groq LLM<br/>gpt-oss-120b"]
    AG -. "asks before deleting" .-> FE
    AG --> T1["Task tools"] --> SQL[("SQLite<br/>tasks, documents list,<br/>chat checkpoints")]
    AG --> T2["Note tools"] --> VDB[("Chroma<br/>vector DB")]
    AG --> T4["Document tools"] --> VDB
    AG --> T3["Weather tool"] --> OM["Open-Meteo API"]
    FE -- "upload PDF" --> BE
    BE -- "extract → chunk → embed" --> VDB
```

| Layer | Tech |
|---|---|
| LLM | Groq (`openai/gpt-oss-120b`, configurable) |
| Speech-to-text | Groq Whisper (`whisper-large-v3-turbo`), browser `MediaRecorder` |
| Agent | LangChain 1.x `create_agent` + LangGraph; middleware for the dynamic prompt, tool-error handling and human-in-the-loop approval |
| Backend | FastAPI, Python 3.13, **uv** for dependencies, Server-Sent Events |
| Memory | LangGraph `SqliteSaver` checkpointer (chats and paused runs), SQLite (tasks, document list), **Chroma** + local `all-MiniLM-L6-v2` embeddings (notes, document chunks) |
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

Open **http://localhost:3000**. Interactive API docs are at http://localhost:8001/docs.

- The first build takes a few minutes. The first note or document you add downloads the embedding model (~80 MB) once; it's then cached in a Docker volume.
- Voice input needs microphone permission, and browsers only allow the microphone on `localhost` or HTTPS.

### Things to try

- "Add 'pay electricity bill' to my tasks for Friday"
- "What's on my list this week?" / "Mark the electricity bill as done"
- "Remember: the car service centre number is 98xxxxxx", then later "What was the number for the car garage?"
- "Will it rain tomorrow? Should I carry an umbrella?"
- "Delete the electricity bill task" (a confirmation card appears; try both **Delete** and **Cancel**)
- Click the 🎤, say any of the above, check the text, press Enter

**Documents:** upload the fictional samples in [`docs/sample-documents/`](docs/sample-documents/) (a washing-machine warranty and a flat rental agreement), then ask:

- "My washing machine is 3 years old and the motor failed. What do I pay for?"
- "If I move out of my flat, how much notice do I give and when do I get my deposit back?"
- "What does my rental agreement say about pets?" (it says nothing, and the agent tells you so)

## Configuration

All settings are environment variables in `.env` (see [`.env.example`](.env.example)).

| Variable | Default | What it does |
|---|---|---|
| `GROQ_API_KEY` | (required) | Your Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Chat model; must support tool calling. `openai/gpt-oss-20b` is faster |
| `USER_TIMEZONE` | `UTC` | IANA timezone (e.g. `Asia/Kolkata`) for "today" and "tomorrow" |
| `USER_CITY` | (empty) | Default city for weather |
| `GROQ_TRANSCRIPTION_MODEL` | `whisper-large-v3-turbo` | Speech-to-text model |
| `TRANSCRIPTION_LANGUAGE` | (auto-detect) | Language code such as `en` |
| `MAX_UPLOAD_MB` | `10` | Largest document upload |
| `MIN_RELEVANCE` | `0.2` | Document search results below this similarity are dropped (the best match is always kept) |
| `FRONTEND_PORT` / `BACKEND_PORT` | `3000` / `8001` | Ports on your machine |

## API

| Method & path | Purpose |
|---|---|
| `POST /api/chat/stream` | Send a message; streams `token`, `tool_start`, `tool_end` (with document `sources`), `confirm` and `done` events |
| `POST /api/chat/resume` | Approve or cancel a paused delete; streams the rest of the run (409 if nothing is pending) |
| `POST /api/chat` | Same as the stream, but returns one JSON response |
| `POST /api/transcribe` | Audio file in, text out (Groq Whisper) |
| `GET / POST /api/documents` | List or upload documents |
| `DELETE /api/documents/{id}` | Delete a document and its search index |
| `GET /api/tasks`, `POST /api/tasks/{id}/toggle` | List tasks; tick one off or back on |
| `GET /api/notes` | Recent notes |
| `GET /api/health` | Health check and the active model |

## Engineering highlights

Problems found and solved while building this:

- **Confirmations that survive real use.** `HumanInTheLoopMiddleware` pauses the graph before any delete tool runs, and the checkpointer keeps the paused run. `POST /api/chat/resume` continues it with the user's decision. The hard part was a user who ignores the card and types something else. The first version resumed with a rejection, which cost a hidden model call, and gpt-oss then retried the same delete twice before answering (14 s, plus a confused, duplicated reply). Now the paused tool calls are closed by writing a "not done" result straight into the saved state (`update_state`), with no model call, and the new message is answered in about 1 s. The cards describe the real item, and the prompt tells the model not to also ask "are you sure?" in text, so you're never asked twice.
- **RAG that searches when it should, and only then.** At first the agent answered "how much notice do I give for my flat?" from general knowledge, even though the rental agreement had been uploaded, because it didn't know the file existed. The system prompt now lists the uploaded documents on every call, so the agent searches them first. Another question made it search four times in a row; it now retries once at most, then says the document doesn't cover it.
- **Retrieval quality.** Every chunk keeps its file name and page number, and each result carries a ready-made citation label (`cite_as`), so the model doesn't have to build one. Results below a measured relevance cutoff (0.2 cosine similarity) are dropped, while the best match is always kept. Re-uploading a file replaces the old version instead of duplicating its chunks.
- **Citations that survive real model output.** gpt-oss sometimes cites as `【file.pdf, p. 2】` or `[ file‑name.pdf, p. 2 ]`, with non-breaking hyphens (U+2011) and narrow spaces. The UI normalizes Unicode, dashes and spacing before matching citations, so the Sources list still finds them.
- **Streaming an agent, not just an LLM.** `POST /api/chat/stream` combines two LangGraph stream modes: `messages` gives the LLM's tokens and `updates` gives each finished step. Together they become `token` / `tool_start` / `tool_end` / `confirm` / `done` events. Text the model writes *before* a tool call is a preamble, so it is dropped from the final reply. The browser reads the stream with `fetch` (EventSource only supports GET), and nginx buffering is turned off for that route.
- **Voice input you can trust.** Browsers record in different formats (Chrome and Firefox use webm/ogg with Opus, Safari uses mp4), so the recorder picks one the browser supports and sends the matching file extension for Whisper to read. The transcript goes into the message box rather than being sent straight away, so a misheard word never turns into a wrong task. Recordings stop after 2 minutes, and near-empty ones are rejected before they reach the API.
- **Reliable dates.** The model once treated "Monday" as tomorrow. LLMs are weak at weekday arithmetic, so the prompt includes a ready-made 7-day calendar (via LangChain `dynamic_prompt` middleware), and a unit test covers it.
- **Tools that can't break the conversation.** Groq rejects empty tool results, and LangChain treats a returned list as message content blocks. Every tool returns a non-empty JSON string, with a regression test.
- **Graceful tool failures.** A `wrap_tool_call` middleware turns tool exceptions into messages the model can read, so a bad input (e.g. "next Friday" as a date) leads to a helpful reply instead of a 500 error.
- **Portable runtime.** Windows Smart App Control blocked a native dependency (`xxhash`) of LangGraph. Running the stack in Linux containers solves this, and lets anyone run it with one command.

## Testing

26 end-to-end tests run the **real** agent graph, tools, SQLite and Chroma, with a scripted fake LLM in place of Groq. They need no API key, are deterministic, and run in CI on every push (together with ruff, the frontend lint and type-check, and the Docker builds).

| Area | What's covered |
|---|---|
| Agent and tools | Adding tasks and ticking them off, saving and searching notes, recovering from tool errors, non-empty tool results, the weekday calendar, chat memory per thread |
| Streaming | Event order (tools, then tokens, then done); preambles dropped from the final reply; sources included for document answers |
| Documents | Page-level search on a PDF the tests build in code, text-file citations, re-upload replacing the old version, clear errors for bad files, deletion removing every chunk |
| Confirmations | Pause then approve, cancel, a new message while a delete is pending (and the saved history it leaves), resuming with nothing pending |
| Voice | Transcription with a fake Groq client, plus clear errors for bad recordings |

The fake LLM streams text and tool calls like a real provider; LangChain's built-in fake model can't stream tool calls.

## Project structure

```
├── docker-compose.yml          # chroma + backend + frontend
├── .github/workflows/ci.yml    # lint, tests, frontend build, Docker build
├── backend/
│   ├── Dockerfile              # uv-based image
│   ├── pyproject.toml, uv.lock
│   ├── app/
│   │   ├── main.py             # FastAPI routes: chat (stream, resume), tasks, notes, documents, transcribe
│   │   ├── agent.py            # agent, dynamic prompt, error middleware, memory
│   │   ├── confirmations.py    # which tools need approval, and how each is described
│   │   ├── documents.py        # RAG: extract, chunk, embed, search, delete
│   │   ├── transcription.py    # voice input: Groq Whisper speech-to-text
│   │   ├── config.py           # settings from environment variables
│   │   ├── db.py               # SQLite tasks + document list
│   │   ├── memory.py           # Chroma collections, notes
│   │   └── tools/              # tasks, notes, documents, weather
│   └── tests/test_agent.py     # end-to-end tests with a fake LLM
├── docs/                       # beginner tutorial (tutorial.html + its builder), screenshots, sample PDFs
└── frontend/
    ├── Dockerfile, nginx.conf  # Vite build served by nginx, /api proxied
    └── src/
        ├── App.tsx             # chat, streaming, sidebar
        ├── api.ts              # typed API client + SSE reader
        ├── useVoiceInput.ts    # microphone recording + transcription
        └── components/         # ConfirmCard, Sources, DocumentsPanel
```

## Development

**Frontend with hot reload** (backend in Docker):

```bash
docker compose up -d chroma backend
cd frontend && npm install && npm run dev     # http://localhost:5173
```

**Backend checks** (needs [uv](https://docs.astral.sh/uv/); run from the repository root):

```bash
(cd backend && uv run ruff check . && uv run ruff format --check .)
docker compose up -d chroma
docker compose run --rm -v ./backend/tests:/app/tests backend uv run --no-sync --with pytest pytest -q
```

**Add a tool:** write a `@tool` function in `backend/app/tools/` (its docstring is what the model reads) and add it to `ALL_TOOLS`. If it deletes or changes something important, add it to `CONFIRM_TOOLS` in `confirmations.py` so it asks first. Then run `docker compose up -d --build backend`.

**Update the tutorial after changing code:** the code in `docs/tutorial.html` is generated from the real files. Rebuild it with `uv run --no-project --with pygments python docs/tutorial/build.py`. The build fails if any line of code is missing from the tutorial, which tells you to explain new files in `docs/tutorial/tutorial.src.html`.

**Change the model:** set `GROQ_MODEL` in `.env`. If you get `model_not_found`, list the models your key can use:

```bash
curl -H "Authorization: Bearer $GROQ_API_KEY" https://api.groq.com/openai/v1/models
```

## Limitations and privacy

- **Single user, no login.** Everyone who can open the app shares the same tasks, notes, documents and chats. Run it on your own machine or a private network; don't put it on the public internet as it is (see the deployment plan in the roadmap).
- **Where your data goes.** Tasks, notes, documents and chats are stored in Docker volumes on your machine, and embeddings are computed locally. Groq receives the messages you send, the document passages the agent retrieves for an answer, and your voice recordings.
- **Scanned PDFs** (images of text) can't be read yet, because there's no OCR.

## Roadmap

- [x] Stream replies token by token (Server-Sent Events)
- [x] Chat with your documents: PDF upload to Chroma, with citations
- [x] Ask for confirmation before destructive actions (LangGraph `interrupt`)
- [x] Voice input with Groq Whisper
- [ ] **Live demo deployment** (planned, paused):
  - [ ] Separate data per visitor, with an anonymous session cookie
  - [ ] Demo mode: rate limits, daily data reset, demo banner
  - [ ] Production Compose file with Caddy for automatic HTTPS (needed for the microphone)
  - [ ] Deploy on every push to `main` (GitHub Container Registry, then SSH to a small VPS)
- [ ] OCR for scanned PDFs
- [ ] Daily morning briefing (tasks + weather + news)
- [ ] Tracing with LangSmith and a tool-selection eval set

## Author

**Arup Biswas**, AI Engineer
[GitHub](https://github.com/arupbiswas-tech) · [LinkedIn](https://www.linkedin.com/in/arup-biswas-ai-engineer/)

If you find this useful, a ⭐ on the repo is appreciated.

## License

[MIT](LICENSE)
