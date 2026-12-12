"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _parse_int(value: str | None, default: int) -> int:
    if not value:
        return default
    try:
        parsed = int(value)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    llm_provider: str
    groq_api_key: str
    groq_model: str
    ollama_base_url: str
    ollama_model: str
    database_url: str
    backend_url: str
    request_timeout: int


def get_settings() -> Settings:
    """Read current environment variables into a Settings object."""
    load_dotenv(BASE_DIR / ".env", override=False)
    default_db = f"sqlite:///{(BASE_DIR / 'data' / 'leads.db').as_posix()}"
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq",
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
        or "llama-3.1-8b-instant",
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        .strip()
        .rstrip("/")
        or "http://localhost:11434",
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip() or "qwen2.5:3b",
        database_url=os.getenv("DATABASE_URL", default_db).strip() or default_db,
        backend_url=os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
        .strip()
        .rstrip("/")
        or "http://127.0.0.1:8000",
        request_timeout=_parse_int(os.getenv("REQUEST_TIMEOUT"), 30),
    )
