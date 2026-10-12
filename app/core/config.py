"""Application settings and environment configuration using Pydantic v2 Settings."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for PumpGuard service components."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General
    ENVIRONMENT: Literal["development", "production", "test"] = "development"
    APP_NAME: str = "PumpGuard"
    LOG_LEVEL: str = "INFO"
    API_PORT: int = 8000
    DASHBOARD_PORT: int = 8501

    # Database URLs
    DATABASE_URL: str = Field(
        default="sqlite:///./pumpguard.db",
        description="Primary database connection string (PostgreSQL for prod, SQLite for local/test)",
    )
    TEST_DATABASE_URL: str = "sqlite:///./test_pumpguard.db"

    # Redis Cache
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_CACHE_TTL_SECONDS: int = 3600

    # Security & Admin Access
    ADMIN_API_KEY: str = "pumpguard_viva_admin_secret_key_2026"
    RATE_LIMIT_PER_MINUTE: int = 60

    # LLM Settings (LangGraph Explanation Engine)
    LLM_PROVIDER: Literal["deterministic_fallback", "openai", "anthropic", "gemini"] = (
        "deterministic_fallback"
    )
    LLM_API_KEY: str | None = None
    LLM_MODEL_NAME: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.0

    # Feature Flags
    ENABLE_SOCIAL_SIGNALS: bool = False
    ENABLE_BHAVCOPY_FALLBACK: bool = True


# Global settings instance
settings = Settings()
