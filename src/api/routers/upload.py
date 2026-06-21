"""CSV data upload endpoint — requires JWT authentication."""

from __future__ import annotations

import io
import logging
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from src.api.dependencies import get_current_user

logger = logging.getLogger(__name__)

router = APIRouter(tags=["upload"])

# Maximum upload size: 50 MB
_MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024

# Required columns that must appear in uploaded CSV
_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {"latitude", "longitude", "violation_type", "created_datetime", "police_station"}
)


class UploadSummary(BaseModel):
    """Summary of a successfully ingested CSV upload."""

    filename: str = Field(..., description="Original uploaded filename")
    total_rows: int = Field(..., description="Total rows in uploaded file", ge=0)
    valid_rows: int = Field(..., description="Rows with valid coordinates", ge=0)
    invalid_rows: int = Field(..., description="Rows dropped (zero/out-of-bbox coords)", ge=0)
    columns_found: list[str] = Field(..., description="Columns detected in the file")
    status: str = Field(..., description="Ingestion status: OK | PARTIAL | FAILED")


@router.post(
    "/upload",
    response_model=UploadSummary,
    summary="Upload a parking violation CSV",
    description=(
        "Upload a CSV file containing parking violation records. "
        "Validates structure, filters invalid coordinates, and returns a summary. "
        "**Requires JWT authentication.**"
    ),
    status_code=status.HTTP_200_OK,
)
async def upload_violations(
    file: Annotated[UploadFile, File(description="CSV file with parking violation records")],
    current_user: dict[str, Any] = Depends(get_current_user),
) -> UploadSummary:
    """Ingest and validate an uploaded parking violation CSV.

    Validates the following:
    - File is a valid UTF-8 CSV
    - Required columns are present
    - Coordinates fall within the Bengaluru bounding box

    Args:
        file: The uploaded CSV file.
        current_user: JWT-authenticated user payload.

    Returns:
        UploadSummary with row counts and ingestion status.

    Raises:
        HTTPException: 400 for invalid CSV; 413 if file exceeds size limit.
    """
    logger.info(
        "CSV upload initiated by user: %s, file: %s",
        current_user.get("sub", "unknown"),
        file.filename,
    )

    if file.content_type not in ("text/csv", "application/csv", "application/octet-stream"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Expected a CSV file, received content-type: {file.content_type}",
        )

    raw_bytes: bytes = await file.read()

    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    except Exception as exc:
        logger.warning("CSV parse failed for file %s: %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not parse CSV: {exc}",
        ) from exc

    columns_found = list(df.columns)
    missing = _REQUIRED_COLUMNS - set(columns_found)
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Missing required columns: {sorted(missing)}",
        )

    total_rows = len(df)

    # Filter invalid coordinates
    from src.utils.constants import BENGALURU_BBOX

    valid_mask = (
        (df["latitude"] != 0.0)
        & (df["longitude"] != 0.0)
        & df["latitude"].between(BENGALURU_BBOX["lat_min"], BENGALURU_BBOX["lat_max"])
        & df["longitude"].between(BENGALURU_BBOX["lon_min"], BENGALURU_BBOX["lon_max"])
    )
    valid_df = df[valid_mask]
    valid_rows = len(valid_df)
    invalid_rows = total_rows - valid_rows

    logger.info(
        "CSV upload validated: total=%d, valid=%d, invalid=%d, file=%s",
        total_rows,
        valid_rows,
        invalid_rows,
        file.filename,
    )

    ingest_status = "OK" if invalid_rows == 0 else ("PARTIAL" if valid_rows > 0 else "FAILED")

    return UploadSummary(
        filename=file.filename or "unknown",
        total_rows=total_rows,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        columns_found=columns_found,
        status=ingest_status,
    )
