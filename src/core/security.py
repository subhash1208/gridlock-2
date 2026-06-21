"""JWT token creation and verification (in-memory stub, no database)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from jose import JWTError, jwt

from src.core.config import get_settings

logger = logging.getLogger(__name__)


def create_access_token(
    data: dict[str, Any],
    expires_delta: timedelta | None = None,
) -> str:
    """Create a signed JWT access token.

    Args:
        data: Payload claims to embed in the token (e.g. {"sub": "user@example.com"}).
        expires_delta: Optional custom expiry duration.
            Defaults to settings.JWT_EXPIRE_MINUTES when None.

    Returns:
        Encoded JWT string.
    """
    settings = get_settings()
    to_encode: dict[str, Any] = data.copy()

    if expires_delta is not None:
        expire = datetime.now(tz=timezone.utc) + expires_delta
    else:
        expire = datetime.now(tz=timezone.utc) + timedelta(
            minutes=settings.JWT_EXPIRE_MINUTES
        )

    to_encode["exp"] = expire
    encoded_jwt: str = jwt.encode(
        to_encode,
        settings.JWT_SECRET,
        algorithm=settings.JWT_ALGORITHM,
    )
    logger.debug("Access token created for subject: %s", data.get("sub", "unknown"))
    return encoded_jwt


def verify_token(token: str) -> dict[str, Any]:
    """Verify a JWT token and return its decoded payload.

    Args:
        token: JWT token string to verify and decode.

    Returns:
        Decoded token payload as a dictionary.

    Raises:
        JWTError: If the token is invalid, expired, or tampered with.
    """
    settings = get_settings()
    payload: dict[str, Any] = jwt.decode(
        token,
        settings.JWT_SECRET,
        algorithms=[settings.JWT_ALGORITHM],
    )
    logger.debug("Token verified for subject: %s", payload.get("sub", "unknown"))
    return payload
