"""Application configuration loaded from .env and config/settings.yaml."""

from __future__ import annotations

import functools
import logging

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and settings.yaml.

    Environment variables take precedence over yaml defaults.
    Secrets (JWT_SECRET, API keys) must be set via .env or environment.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # -- Application -----------------------------------------------------------
    APP_NAME: str = "Namma Traffic Lens"
    VERSION: str = "1.0.0"
    DEBUG: bool = False

    # -- Server ----------------------------------------------------------------
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    API_PREFIX: str = "/api/v1"

    # -- CORS ------------------------------------------------------------------
    CORS_ORIGINS: list[str] = Field(default=["*"])

    # -- JWT -------------------------------------------------------------------
    JWT_SECRET: str = "change-me-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60

    # -- Database --------------------------------------------------------------
    DUCKDB_PATH: str = ":memory:"

    # -- Data ------------------------------------------------------------------
    DATA_DIR: str = "data/processed"

    # -- Logging ---------------------------------------------------------------
    LOG_LEVEL: str = "INFO"

    # -- Rate limiting ---------------------------------------------------------
    RATE_LIMIT: int = 30

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Ensure log level is a valid Python logging level.

        Args:
            value: Log level string to validate.

        Returns:
            Uppercase validated log level string.

        Raises:
            ValueError: If the level is not a recognized logging level.
        """
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.upper()
        if upper not in valid_levels:
            raise ValueError(f"LOG_LEVEL must be one of {valid_levels}, got: {value!r}")
        return upper

    @field_validator("JWT_SECRET")
    @classmethod
    def warn_default_secret(cls, value: str) -> str:
        """Warn when JWT_SECRET is still the default placeholder value.

        Args:
            value: JWT secret string from environment or default.

        Returns:
            The secret value unchanged.
        """
        if value == "change-me-in-production":
            logging.getLogger(__name__).warning(
                "JWT_SECRET is using the default value — "
                "set JWT_SECRET in .env before deploying to production"
            )
        return value


# Note: config/settings.yaml is consumed directly by individual services
# (hotspot_service, scoring_service, etc.) via yaml.safe_load.
# Settings here uses pydantic-settings with environment variables + defaults.


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings instance.

    Uses lru_cache so the Settings object is created only once per process.

    Returns:
        Settings: Fully-populated application settings.
    """
    return Settings()
