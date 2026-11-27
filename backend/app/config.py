"""App settings, read from environment variables (see .env.example)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (Groq)
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_temperature: float = 0.0

    # Voice input (Groq Whisper)
    groq_transcription_model: str = "whisper-large-v3-turbo"
    transcription_language: str = ""  # e.g. "en"; empty = detect automatically
    max_audio_mb: int = 20

    # Chroma vector database (the "chroma" service in docker-compose)
    chroma_host: str = "chroma"
    chroma_port: int = 8000
    chroma_collection: str = "notes"
    chroma_documents_collection: str = "documents"

    # Uploaded documents (RAG)
    max_upload_mb: int = 10
    chunk_size: int = 800  # characters; the embedding model reads ~256 tokens
    chunk_overlap: int = 120
    min_relevance: float = 0.2  # cosine similarity; below this a match is usually unrelated

    # Where SQLite files (tasks + conversation memory) are stored
    data_dir: Path = Path("/data")

    # Personal context the agent uses for dates and weather
    user_timezone: str = "UTC"
    user_city: str = ""

    # Allowed browser origins (the Vite dev server); comma-separated
    cors_origins: str = "http://localhost:5173"


@lru_cache
def get_settings() -> Settings:
    return Settings()
