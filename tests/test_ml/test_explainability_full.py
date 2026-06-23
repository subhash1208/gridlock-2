"""Targeted tests for src.ml.explainability — pushes coverage from 23% to ~80%+."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from src.ml.explainability import compute_shap_explanations, explain_zone_prediction


def _fitted_tree(n: int = 30) -> tuple[DecisionTreeRegressor, pd.DataFrame]:
    """Return a fitted DecisionTree and the training DataFrame."""
    X = pd.DataFrame(
        np.random.default_rng(0).random((n, 3)),
        columns=["hour", "zone_encoded", "lag_yesterday"],
    )
    y = X["hour"] * 2 + X["zone_encoded"]
    model = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y)
    return model, X


class TestComputeShapExplanations:
    def test_returns_expected_keys(self) -> None:
        model, X = _fitted_tree()
        result = compute_shap_explanations(model, X)
        assert "shap_values" in result
        assert "global_importance" in result
        assert "local_explanations" in result
        assert "expected_value" in result

    def test_global_importance_length_matches_features(self) -> None:
        model, X = _fitted_tree()
        result = compute_shap_explanations(model, X)
        assert len(result["global_importance"]) == X.shape[1]

    def test_global_importance_has_required_keys(self) -> None:
        model, X = _fitted_tree()
        result = compute_shap_explanations(model, X)
        first = result["global_importance"][0]
        assert "feature" in first
        assert "mean_abs_shap" in first
        assert "rank" in first

    def test_global_importance_rank_1_is_highest(self) -> None:
        model, X = _fitted_tree()
        result = compute_shap_explanations(model, X)
        importance = result["global_importance"]
        # rank 1 should have the highest mean_abs_shap
        rank1 = next(d for d in importance if d["rank"] == 1)
        max_val = max(d["mean_abs_shap"] for d in importance)
        assert rank1["mean_abs_shap"] == pytest.approx(max_val)

    def test_local_explanations_capped_at_50(self) -> None:
        model, X = _fitted_tree(n=60)
        result = compute_shap_explanations(model, X)
        assert len(result["local_explanations"]) == 50

    def test_local_explanations_structure(self) -> None:
        model, X = _fitted_tree()
        result = compute_shap_explanations(model, X)
        local = result["local_explanations"][0]
        assert "sample_idx" in local
        assert "predicted_value" in local
        assert "top_drivers" in local
        top = local["top_drivers"][0]
        assert "feature" in top
        assert "shap_value" in top
        assert top["direction"] in ("increases", "decreases")

    def test_single_row_input(self) -> None:
        model, X = _fitted_tree()
        single = X.iloc[:1]
        result = compute_shap_explanations(model, single)
        assert len(result["global_importance"]) == 3
        assert len(result["local_explanations"]) == 1

    def test_custom_feature_names(self) -> None:
        model, X = _fitted_tree()
        names = ["alpha", "beta", "gamma"]
        result = compute_shap_explanations(model, X, feature_names=names)
        feature_names_in_result = {d["feature"] for d in result["global_importance"]}
        assert feature_names_in_result == set(names)


class TestExplainZonePrediction:
    def test_returns_zone_explanation(self) -> None:
        from src.core.types import ZoneExplanation
        model, X = _fitted_tree()
        result = explain_zone_prediction(model, X.iloc[:1], zone_name="Test Zone")
        assert isinstance(result, ZoneExplanation)

    def test_zone_name_in_explanation(self) -> None:
        model, X = _fitted_tree()
        result = explain_zone_prediction(model, X.iloc[:1], zone_name="Koramangala")
        assert "Koramangala" in result.explanation_text

    def test_explanation_text_nonempty(self) -> None:
        model, X = _fitted_tree()
        result = explain_zone_prediction(model, X.iloc[:1], zone_name="Zone A")
        assert len(result.explanation_text) > 0

    def test_drivers_list(self) -> None:
        model, X = _fitted_tree()
        result = explain_zone_prediction(model, X.iloc[:1], zone_name="Zone B")
        assert isinstance(result.drivers, list)
