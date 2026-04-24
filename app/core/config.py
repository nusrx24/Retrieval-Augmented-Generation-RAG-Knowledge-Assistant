"""
app/core/config.py
------------------
Centralized settings management using Pydantic BaseSettings.
All configuration is sourced from environment variables / .env file.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from the .env file.
    Pydantic validates all types at startup — fail-fast configuration.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # --- OpenAI ---
    openai_api_key: str = Field(..., description="OpenAI API key")

    # --- LLM ---
    llm_model_name: str = Field(default="gpt-4o-mini", description="OpenAI chat model")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    embedding_model_name: str = Field(default="text-embedding-3-small")

    # --- Chunking ---
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    # --- Storage ---
    raw_docs_path: str = Field(default="app/data/raw_docs")
    vector_store_path: str = Field(default="app/data/vector_store")
    faiss_index_name: str = Field(default="knowledge_index")

    # --- API ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, gt=0, le=65535)
    log_level: str = Field(default="info")

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_less_than_chunk(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 1000)
        if v >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({v}) must be strictly less than chunk_size ({chunk_size})"
            )
        return v

    def get_raw_docs_path(self) -> Path:
        path = Path(self.raw_docs_path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_vector_store_path(self) -> Path:
        path = Path(self.vector_store_path)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Cached singleton accessor for Settings.
    Using lru_cache ensures .env is parsed exactly once per process lifetime.
    """
    return Settings()
