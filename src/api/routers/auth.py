"""JWT authentication router — token issuance."""

from __future__ import annotations

import logging
import os
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from src.core.security import create_access_token

logger = logging.getLogger(__name__)

router = APIRouter(tags=["auth"])

# ---------------------------------------------------------------------------
# Demo credentials — loaded from environment for security.
# Fallback values for local development only.
# ---------------------------------------------------------------------------
_DEMO_USERS: dict[str, str] = {
    "admin": os.environ.get("DEMO_ADMIN_PASS", "change-me"),
    "viewer": os.environ.get("DEMO_VIEWER_PASS", "change-me"),
}


class TokenResponse(BaseModel):
    """JWT token response."""

    access_token: str = Field(..., description="Signed JWT access token")
    token_type: str = Field(default="bearer", description="Token type (always 'bearer')")


@router.post(
    "/auth/token",
    response_model=TokenResponse,
    summary="Obtain a JWT access token",
    description=(
        "Exchange username/password credentials for a signed JWT token. "
        "Use the returned token as a Bearer header on protected endpoints."
    ),
)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
) -> TokenResponse:
    """Authenticate a user and return a JWT access token.

    Args:
        form_data: OAuth2 form data with username and password fields.

    Returns:
        TokenResponse with signed JWT and token type.

    Raises:
        HTTPException: 401 if credentials are invalid.
    """
    expected_password = _DEMO_USERS.get(form_data.username)
    if expected_password is None or form_data.password != expected_password:
        logger.warning("Failed login attempt for username: %s", form_data.username)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(
        data={"sub": form_data.username},
        expires_delta=timedelta(hours=8),
    )
    logger.info("Token issued for user: %s", form_data.username)
    return TokenResponse(access_token=token, token_type="bearer")
