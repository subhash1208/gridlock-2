"""Tests for src.ml.explainability — graceful handling when SHAP is absent."""
from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from src.ml.explainability import compute_shap_explanations, explain_zone_prediction
from src.core.types import ZoneExplanation


def test_compute_shap_explanations_no_shap_returns_error_dict() -> None:
    """When shap is not importable, function returns error dict — no crash."""
    with patch.dict("sys.modules", {"shap": None}):
        result = compute_shap_explanations(object(), pd.DataFrame({"a": [1]}))
    assert "error" in result
    assert result["shap_values"].size == 0


def test_explain_zone_prediction_no_shap_returns_zone_explanation() -> None:
    """explain_zone_prediction must return ZoneExplanation even without shap."""
    with patch.dict("sys.modules", {"shap": None}):
        result = explain_zone_prediction(
            object(),
            pd.DataFrame({"a": [1.0]}),
            "TestZone",
        )
    assert isinstance(result, ZoneExplanation)
    assert result.zone == "TestZone"
    assert "unavailable" in result.explanation_text.lower()
