"""SHAP-based model explainability for violation prediction.

Provides TreeExplainer integration for LightGBM/XGBoost models, generating
both local (per-prediction) and global (feature importance) explanations.
Zero I/O — accepts models and data, returns explanation structures.

References:
    Lundberg & Lee (2017). "A Unified Approach to Interpreting Model Predictions."
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.core.types import ZoneExplanation

logger = logging.getLogger(__name__)


def compute_shap_explanations(
    model: Any,
    X: pd.DataFrame,
    feature_names: list[str] | None = None,
    top_n_features: int = 5,
) -> dict[str, Any]:
    """Compute SHAP values for a tree-based model's predictions.

    Uses TreeExplainer (exact, fast for gradient boosting models) to
    generate feature attributions.  Provides both global importance
    rankings and per-sample local explanations.

    Args:
        model: Trained tree-based model (LightGBM, XGBoost, CatBoost).
        X: Feature DataFrame to explain (each row = one prediction).
        feature_names: Column names for display. If None, uses X.columns.
        top_n_features: Number of top features per local explanation.

    Returns:
        Dictionary with SHAP results.

    Schema:
        shap_values (np.ndarray): SHAP values matrix, shape (n_samples, n_features).
        expected_value (float): Base value (average model output).
        global_importance (list[dict]): Feature importance ranked by mean |SHAP|.
            Each dict: {feature, mean_abs_shap, rank}.
        local_explanations (list[dict]): Per-sample top drivers.
            Each dict: {sample_idx, predicted_value, top_drivers: [{feature, shap_value, direction}]}.
    """
    try:
        import shap
    except ImportError:
        logger.warning("SHAP not installed — returning empty explanations")
        return {
            "shap_values": np.array([]),
            "expected_value": 0.0,
            "global_importance": [],
            "local_explanations": [],
            "error": "shap package not installed",
        }

    if feature_names is None:
        feature_names = list(X.columns)

    logger.info("Computing SHAP TreeExplainer on %d samples, %d features", len(X), len(feature_names))

    # TreeExplainer — exact SHAP for tree-based models
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    expected_value = float(explainer.expected_value)

    # Handle multi-output models (take first output)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    # --- Global importance (mean |SHAP|) ---
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    sorted_indices = np.argsort(mean_abs_shap)[::-1]

    global_importance: list[dict[str, Any]] = []
    for rank, idx in enumerate(sorted_indices):
        global_importance.append({
            "feature": feature_names[idx],
            "mean_abs_shap": round(float(mean_abs_shap[idx]), 6),
            "rank": rank + 1,
        })

    # --- Local explanations (per-sample top drivers) ---
    local_explanations: list[dict[str, Any]] = []
    for i in range(min(len(X), 50)):  # Cap at 50 explanations
        sv = shap_values[i]
        predicted = expected_value + float(np.sum(sv))

        # Top-N features by absolute SHAP value
        top_idx = np.argsort(np.abs(sv))[::-1][:top_n_features]

        top_drivers = []
        for idx in top_idx:
            top_drivers.append({
                "feature": feature_names[idx],
                "shap_value": round(float(sv[idx]), 6),
                "direction": "increases" if sv[idx] > 0 else "decreases",
                "contribution_pct": round(
                    abs(sv[idx]) / max(np.sum(np.abs(sv)), 1e-10) * 100, 1
                ),
            })

        local_explanations.append({
            "sample_idx": i,
            "predicted_value": round(predicted, 4),
            "base_value": round(expected_value, 4),
            "top_drivers": top_drivers,
        })

    logger.info(
        "SHAP complete — top global feature: %s (mean|SHAP|=%.4f)",
        global_importance[0]["feature"] if global_importance else "N/A",
        global_importance[0]["mean_abs_shap"] if global_importance else 0.0,
    )

    return {
        "shap_values": shap_values,
        "expected_value": expected_value,
        "global_importance": global_importance,
        "local_explanations": local_explanations,
    }


def explain_zone_prediction(
    model: Any,
    zone_features: pd.DataFrame,
    zone_name: str,
    feature_names: list[str] | None = None,
) -> ZoneExplanation:
    """Generate a human-readable SHAP explanation for a single zone's prediction.

    Designed for the AI chat interface — produces a natural language summary
    of why a zone received its predicted violation count.

    Args:
        model: Trained tree-based model.
        zone_features: Single-row DataFrame with the zone's features.
        zone_name: Human-readable zone identifier.
        feature_names: Feature column names.

    Returns:
        ZoneExplanation with explanation text and structured driver data.
    """
    result = compute_shap_explanations(
        model, zone_features, feature_names=feature_names, top_n_features=5
    )

    if "error" in result:
        return ZoneExplanation(
            zone=zone_name,
            predicted_value=0.0,
            explanation_text="SHAP explanations unavailable (package not installed).",
            drivers=[],
        )

    if not result["local_explanations"]:
        return ZoneExplanation(
            zone=zone_name,
            predicted_value=0.0,
            explanation_text="No explanation available.",
            drivers=[],
        )

    local = result["local_explanations"][0]
    drivers = local["top_drivers"]

    # Build natural language explanation
    increasing = [d for d in drivers if d["direction"] == "increases"]
    decreasing = [d for d in drivers if d["direction"] == "decreases"]

    parts: list[str] = []
    if increasing:
        inc_names = ", ".join(d["feature"] for d in increasing[:3])
        parts.append(f"driven up by {inc_names}")
    if decreasing:
        dec_names = ", ".join(d["feature"] for d in decreasing[:2])
        parts.append(f"moderated by {dec_names}")

    explanation = (
        f"Prediction for {zone_name}: {local['predicted_value']:.1f} violations. "
        f"{'This is ' + '; '.join(parts) + '.' if parts else 'Balanced across factors.'}"
    )

    return ZoneExplanation(
        zone=zone_name,
        predicted_value=local["predicted_value"],
        explanation_text=explanation,
        drivers=drivers,
    )
