"""Centralized configuration, loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    claude_model: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    vectorstore_dir: str = os.getenv("VECTORSTORE_DIR", "./data/chroma")
    pdf_dir: str = os.getenv("PDF_DIR", "./data/pdfs")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    memory_window: int = int(os.getenv("MEMORY_WINDOW", "10"))
    max_agent_iterations: int = int(os.getenv("MAX_AGENT_ITERATIONS", "6"))
    enable_web_search: bool = os.getenv("ENABLE_WEB_SEARCH", "false").lower() == "true"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (dependency-injection entry point)."""
    return Settings()
