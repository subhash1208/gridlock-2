"""Dash application entry point.

Loads data and services at startup, builds the layout, registers all
callbacks, and starts the Dash development server.

Run with::

    python -m src.dashboard.app

or::

    python src/dashboard/app.py

The server listens on http://localhost:8050 by default.
"""

import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging — configure before importing anything else
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import dash_bootstrap_components as dbc
from dash import Dash

# ---------------------------------------------------------------------------
# Local imports — theme first (registers Plotly template)
# ---------------------------------------------------------------------------
import src.dashboard.theme  # noqa: F401 — side-effect: registers bti_dark template

from src.data.loader import get_violations_df
from src.services.deployment_service import DeploymentService
from src.services.hotspot_service import HotspotService
from src.services.scoring_service import ScoringService

from src.dashboard.callbacks import register_all_callbacks
from src.dashboard.layout import build_layout

# ---------------------------------------------------------------------------
# External stylesheets — offline-safe.
# dbc.themes.DARKLY resolves to a CDN URL and breaks offline demo.
# The CSS is downloaded locally to assets/bootstrap-darkly.min.css instead.
# Dash auto-serves everything in assets/ — no external request needed.
# ---------------------------------------------------------------------------
_EXTERNAL_STYLESHEETS: list = []

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> Dash:
    """Initialise and configure the Dash application.

    Returns:
        Fully configured :class:`dash.Dash` instance with layout and
        callbacks registered.
    """
    logger.info("Creating Dash application")

    app = Dash(
        __name__,
        external_stylesheets=_EXTERNAL_STYLESHEETS,
        suppress_callback_exceptions=True,
        serve_locally=True,
        title="Namma Traffic Lens",
        update_title=None,
        meta_tags=[
            {"name": "viewport", "content": "width=device-width, initial-scale=1"},
        ],
    )

    # ------------------------------------------------------------------
    # 1. Load data (cached singleton after first call)
    # ------------------------------------------------------------------
    logger.info("Loading violations dataset…")
    df = get_violations_df()
    logger.info("Dataset loaded: %d rows × %d cols", len(df), len(df.columns))

    # ------------------------------------------------------------------
    # 2. Pre-compute expensive analytics at startup
    # ------------------------------------------------------------------
    logger.info("Computing HDBSCAN hotspot clusters (one-time)…")
    hotspot_svc = HotspotService(df)
    try:
        hotspot_svc.compute_clusters()
        hotspot_summary = hotspot_svc.get_hotspot_summary()
        logger.info("Hotspot summary: %d clusters", len(hotspot_summary))
    except Exception:
        logger.exception("Hotspot clustering failed — dashboard will show empty cluster map")
        hotspot_summary = []

    logger.info("Computing Congestion Impact Scores…")
    scoring_svc = ScoringService(df)
    try:
        top_zones_df = scoring_svc.get_top_zones(n=15)
        logger.info("Top zones computed: %d zones", len(top_zones_df))
    except Exception:
        logger.exception("Scoring failed — fallback to empty DataFrame")
        import pandas as pd
        top_zones_df = pd.DataFrame()

    logger.info("Computing deployment recommendations…")
    deployment_svc = DeploymentService(df)
    try:
        deployment_recs = deployment_svc.compute_recommendations()
        logger.info("Deployment recommendations: %d zones", len(deployment_recs))
    except Exception:
        logger.exception("Deployment recommendations failed — using empty list")
        deployment_recs = []

    # ------------------------------------------------------------------
    # 3. Build layout
    # ------------------------------------------------------------------
    logger.info("Building layout…")
    app.layout = build_layout(df)

    # ------------------------------------------------------------------
    # 4. Register callbacks
    # ------------------------------------------------------------------
    logger.info("Registering callbacks…")
    register_all_callbacks(
        df=df,
        hotspot_summary=hotspot_summary,
        top_zones_df=top_zones_df,
        deployment_recs=deployment_recs,
    )

    logger.info("Application ready")
    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

app = create_app()

if __name__ == "__main__":
    logger.info("Starting Dash server on http://localhost:8050")
    app.run(debug=False, port=8050, host="0.0.0.0")
