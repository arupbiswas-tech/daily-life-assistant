"""Voice input: turn a short audio recording into text with Groq's Whisper."""

from functools import lru_cache
from pathlib import Path

from groq import Groq

from .config import get_settings

# Formats Whisper on Groq accepts (browsers record webm/ogg/mp4)
AUDIO_TYPES = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".opus", ".wav", ".webm"}


class TranscriptionError(ValueError):
    """A problem with the recording that the user can fix (shown to them as-is)."""


@lru_cache
def client() -> Groq:
    settings = get_settings()
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")
    return Groq(api_key=settings.groq_api_key, max_retries=2)


def transcribe(filename: str, audio: bytes) -> str:
    settings = get_settings()
    filename = Path(filename or "recording.webm").name
    if Path(filename).suffix.lower() not in AUDIO_TYPES:
        raise TranscriptionError(f"Unsupported audio format: {filename}")
    if len(audio) < 1000:  # a few hundred bytes is just a container header, no speech
        raise TranscriptionError("The recording is empty. Hold the mic a little longer.")
    if len(audio) > settings.max_audio_mb * 1024 * 1024:
        raise TranscriptionError(f"The recording is longer than {settings.max_audio_mb} MB.")

    result = client().audio.transcriptions.create(
        file=(filename, audio),
        model=settings.groq_transcription_model,
        language=settings.transcription_language or None,
        # Domain hints help Whisper spell the words this app hears most
        prompt="To-do list, tasks, notes, reminders, weather, documents, warranty, rent.",
        response_format="json",
        temperature=0.0,
    )
    text = (result.text or "").strip()
    if not text:
        raise TranscriptionError("Couldn't hear any words. Try again a little closer to the mic.")
    return text
