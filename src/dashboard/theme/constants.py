"""Dashboard colour tokens for Bengaluru Traffic Intelligence.

All theme colours are defined here as module-level constants so they can be
imported by both the Plotly template builder and CSS generation helpers.
"""

# ---------------------------------------------------------------------------
# Background / surface colours
# ---------------------------------------------------------------------------
BTI_BG: str = "#0F1117"
BTI_PAPER: str = "#1A1D27"
BTI_SURFACE: str = "#21263A"

# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
BTI_TEXT: str = "#E2E8F0"
BTI_TEXT_MUTED: str = "#94A3B8"

# ---------------------------------------------------------------------------
# Brand accents
# ---------------------------------------------------------------------------
BTI_ACCENT: str = "#4F6EF7"
BTI_ACCENT_LIGHT: str = "#7B93FF"

# ---------------------------------------------------------------------------
# Semantic / status
# ---------------------------------------------------------------------------
BTI_DANGER: str = "#EF4444"
BTI_WARNING: str = "#F59E0B"
BTI_SUCCESS: str = "#10B981"

# ---------------------------------------------------------------------------
# Chart categorical palette (7 distinct colours for day-of-week etc.)
# ---------------------------------------------------------------------------
BTI_PALETTE: list[str] = [
    "#4F6EF7",  # blue  (primary)
    "#10B981",  # green
    "#F59E0B",  # amber
    "#EF4444",  # red
    "#A78BFA",  # violet
    "#38BDF8",  # sky
    "#FB923C",  # orange
]

# ---------------------------------------------------------------------------
# Severity gradient (low → high: green → amber → red)
# ---------------------------------------------------------------------------
BTI_SEVERITY_SCALE: list[list] = [
    [0.0, BTI_SUCCESS],
    [0.5, BTI_WARNING],
    [1.0, BTI_DANGER],
]
