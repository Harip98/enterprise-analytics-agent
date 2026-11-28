"""Typed local configuration; credentials are never displayed."""

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EAA_", env_file=".env", extra="ignore")

    database_url: SecretStr | None = None
    admin_database_url: SecretStr | None = None
    reference_date: date = date(2025, 1, 1)
    seed: int = 42
    order_count: int = Field(default=10_000, ge=1, le=100_000)

    provider: Literal["openai", "gemini", "ollama"] = "ollama"
    model: str = "qwen3:8b"
    model_api_key: SecretStr | None = None
    enable_inference: bool = False
    model_timeout: float = Field(default=30, gt=0, le=300)
    request_timeout: float = Field(default=60, gt=0, le=600)
    ollama_url: str = "http://localhost:11434"
    ollama_reasoning: bool = False
    ollama_num_gpu: int | None = Field(default=None, ge=0, le=100)
    ollama_context_tokens: int = Field(default=4096, ge=2048, le=32768)
    embedding_num_gpu: int | None = Field(default=None, ge=0, le=64)
    embedding_provider: Literal["fixture", "openai", "gemini", "ollama"] = "fixture"
    embedding_model: str = "fixture-keyword-v1"
    embedding_dimensions: int = Field(default=32, ge=8, le=4096)
    embedding_api_key: SecretStr | None = None
    documents_dir: Path = Path("data/documents")
    checkpoint_path: Path = Path("data/generated/checkpoints.sqlite")
    api_key: SecretStr | None = None
    admin_api_key: SecretStr | None = None
    max_sessions: int = Field(default=1000, ge=1, le=10000)
    max_concurrent: int = Field(default=4, ge=1, le=16)
    tracing: bool = False

    max_output_tokens: int = Field(default=2000, ge=128, le=8000)

    session_ttl_hours: float = Field(default=24, gt=0, le=24 * 90)

    @field_validator(
        "ollama_num_gpu",
        "embedding_num_gpu",
        "database_url",
        "admin_database_url",
        "model_api_key",
        "embedding_api_key",
        "api_key",
        "admin_api_key",
        mode="before",
    )
    @classmethod
    def blank_optional_is_unset(cls, value: object) -> object:
        """Blank .env/Compose entries mean "not configured", never an empty credential."""
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        return None if isinstance(raw, str) and not raw.strip() else value
