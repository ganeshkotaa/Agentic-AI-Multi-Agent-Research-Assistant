from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"


@dataclass(slots=True)
class Settings:
    google_api_key: str
    embedding_model: str
    chat_model: str
    max_results: int = 12


def load_settings() -> Settings:
    load_dotenv(ROOT_DIR / ".env")
    embedding_model = os.getenv(
        "DEFAULT_EMBEDDING_MODEL", "models/gemini-embedding-001"
    )
    if embedding_model in {
        "text-embedding-004",
        "models/text-embedding-004",
        "gemini-embedding-001",
    }:
        embedding_model = "models/gemini-embedding-001"
    chat_model = os.getenv("DEFAULT_CHAT_MODEL", "gemini-2.5-flash").strip()
    if chat_model in {
        "gemini-1.5-flash",
        "models/gemini-1.5-flash",
    }:
        chat_model = "gemini-2.5-flash"

    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        embedding_model=embedding_model,
        chat_model=chat_model,
    )
