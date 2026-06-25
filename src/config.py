"""Application configuration loaded from environment variables.

All secrets (Gemini API key, Postgres connection string) come from a local
`.env` file and are never hardcoded. Import `load_settings()` to get a
validated, typed settings object.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from .errors import ConfigError

# Supported embedding dimensions for gemini-embedding-001 (MRL truncation).
# Values <= 2000 can be indexed by pgvector (HNSW / IVFFlat).
SUPPORTED_DIMS = {768, 1536, 3072}


@dataclass(frozen=True)
class Settings:
    """Validated application settings."""

    gemini_api_key: str
    postgres_url: str
    embedding_model: str
    embedding_dim: int


def load_settings() -> Settings:
    """Load and validate settings from the environment / `.env` file.

    Raises:
        ConfigError: if a required variable is missing or invalid.
    """
    load_dotenv()  # reads .env from the current working directory if present

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    postgres_url = os.getenv("POSTGRES_URL", "").strip()
    embedding_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip()
    embedding_dim_raw = os.getenv("EMBEDDING_DIM", "768").strip()

    if not gemini_api_key:
        raise ConfigError("GEMINI_API_KEY is not set. Add it to your .env file.")
    if not postgres_url:
        raise ConfigError("POSTGRES_URL is not set. Add it to your .env file.")

    try:
        embedding_dim = int(embedding_dim_raw)
    except ValueError:
        raise ConfigError(f"EMBEDDING_DIM must be an integer, got '{embedding_dim_raw}'.")

    if embedding_dim not in SUPPORTED_DIMS:
        raise ConfigError(
            f"EMBEDDING_DIM must be one of {sorted(SUPPORTED_DIMS)}, got {embedding_dim}."
        )

    return Settings(
        gemini_api_key=gemini_api_key,
        postgres_url=postgres_url,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
    )
