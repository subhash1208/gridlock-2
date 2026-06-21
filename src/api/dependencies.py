"""Shared FastAPI dependency providers."""

from __future__ import annotations

import logging
from collections.abc import Generator
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError

from src.core.config import Settings, get_settings
from src.core.db import DuckDBManager
from src.core.security import verify_token

logger = logging.getLogger(__name__)

# tokenUrl points to the auth endpoint so Swagger UI OAuth2 flow works
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/token",
    auto_error=False,
)


def get_db() -> Generator[DuckDBManager, None, None]:
    """Yield the DuckDB manager instance.

    Connects to DuckDB (no-op if already connected) and yields the manager.
    On error, raises HTTP 503 Service Unavailable.

    Yields:
        DuckDBManager: The application-wide database manager.
    """
    db = DuckDBManager()
    try:
        db.connect()
        yield db
    except Exception as exc:
        logger.exception("DuckDB dependency failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable — please try again.",
        ) from exc


def get_current_user(
    token: str | None = Depends(oauth2_scheme),
) -> dict[str, Any]:
    """Verify the JWT Bearer token and return the decoded user payload.

    Args:
        token: Bearer token extracted from the Authorization header.
            None if no Authorization header is present.

    Returns:
        Decoded JWT payload dictionary (e.g. {"sub": "admin", "exp": ...}).

    Raises:
        HTTPException: 401 Unauthorized if token is absent or invalid.
    """
    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated — provide a Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = verify_token(token)
        return payload
    except JWTError as exc:
        logger.warning("Token verification failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_settings_dep() -> Settings:
    """Return the cached application settings as a FastAPI dependency.

    Returns:
        Settings: Application settings loaded from .env and settings.yaml.
    """
    return get_settings()
