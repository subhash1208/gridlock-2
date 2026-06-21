"""Theme package for the Bengaluru Traffic Intelligence dashboard.

Exports colour constants and ensures the custom Plotly template is registered
when this package is imported.
"""

from src.dashboard.theme.constants import (
    BTI_ACCENT,
    BTI_ACCENT_LIGHT,
    BTI_BG,
    BTI_DANGER,
    BTI_PALETTE,
    BTI_PAPER,
    BTI_SEVERITY_SCALE,
    BTI_SUCCESS,
    BTI_SURFACE,
    BTI_TEXT,
    BTI_TEXT_MUTED,
    BTI_WARNING,
)

# Side-effect import: registers the "bti_dark" Plotly template
import src.dashboard.theme.plotly_template  # noqa: F401

__all__ = [
    "BTI_ACCENT",
    "BTI_ACCENT_LIGHT",
    "BTI_BG",
    "BTI_DANGER",
    "BTI_PALETTE",
    "BTI_PAPER",
    "BTI_SEVERITY_SCALE",
    "BTI_SUCCESS",
    "BTI_SURFACE",
    "BTI_TEXT",
    "BTI_TEXT_MUTED",
    "BTI_WARNING",
]
