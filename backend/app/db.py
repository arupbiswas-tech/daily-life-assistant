"""SQLite storage for tasks and the list of uploaded documents."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

from .config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT    NOT NULL,
    due_date   TEXT,               -- YYYY-MM-DD or NULL
    done       INTEGER NOT NULL DEFAULT 0,
    created_at TEXT    NOT NULL
);

-- One row per uploaded file; its text chunks live in Chroma
CREATE TABLE IF NOT EXISTS documents (
    id          TEXT    PRIMARY KEY,
    filename    TEXT    NOT NULL,
    pages       INTEGER NOT NULL,
    chunks      INTEGER NOT NULL,
    size_bytes  INTEGER NOT NULL,
    uploaded_at TEXT    NOT NULL
);
"""


def db_path() -> str:
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return str(settings.data_dir / "assistant.db")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


def add_task(title: str, due_date: str | None = None) -> dict:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO tasks (title, due_date, created_at) VALUES (?, ?, ?)",
            (title, due_date, datetime.now().isoformat(timespec="seconds")),
        )
        return get_task(cur.lastrowid, conn)


def get_task(task_id: int, conn: sqlite3.Connection) -> dict:
    row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return _to_dict(row) if row else {}


def list_tasks(include_done: bool = False, due_date: str | None = None) -> list[dict]:
    query = "SELECT * FROM tasks WHERE 1=1"
    params: list = []
    if not include_done:
        query += " AND done = 0"
    if due_date:
        query += " AND due_date = ?"
        params.append(due_date)
    query += " ORDER BY done, due_date IS NULL, due_date, id"
    with connect() as conn:
        return [_to_dict(r) for r in conn.execute(query, params).fetchall()]


def set_task_done(task_id: int, done: bool = True) -> dict:
    with connect() as conn:
        conn.execute("UPDATE tasks SET done = ? WHERE id = ?", (int(done), task_id))
        return get_task(task_id, conn)


def find_task(task_id: int) -> dict:
    with connect() as conn:
        return get_task(task_id, conn)


def delete_task(task_id: int) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,)).rowcount > 0


def add_document(doc: dict) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO documents (id, filename, pages, chunks, size_bytes, uploaded_at)"
            " VALUES (:id, :filename, :pages, :chunks, :size_bytes, :uploaded_at)",
            doc,
        )


def list_documents() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
        return [dict(r) for r in rows]


def find_documents_by_filename(filename: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM documents WHERE filename = ?", (filename,)).fetchall()
        return [dict(r) for r in rows]


def delete_document(doc_id: str) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount > 0


def _to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["done"] = bool(d["done"])
    return d
