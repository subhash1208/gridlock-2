"""Feature-disjoint stacking with Ridge meta-learner.

Trains 5 LightGBM base models on disjoint feature groups, generates OOF
predictions, and trains a Ridge meta-learner to combine them optimally.

Each base model sees a strictly non-overlapping feature subset so the
meta-learner exploits complementary views of the problem:
  - lag        : pure temporal autocorrelation (demand_d48 family)
  - temporal   : time-of-day / day-of-week rhythms
  - spatial    : geohash location patterns
  - weather_road: external condition effects
  - all        : full feature set (anchor model)

The SAME KFold split is used for every base model to prevent OOF leakage.
"""

from __future__ import annotations

import logging
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature group definitions (strictly disjoint across groups 1–4)
# ---------------------------------------------------------------------------

GROUP_1_LAG: list[str] = [
    "demand_d48",
    "demand_d48_t-1",
    "demand_d48_t+1",
    "demand_d48_t-4",
    "demand_d48_t+4",
    "demand_d48_roll3",
    "demand_prev_slot",
    "demand_d48_corrected",
    "d49_d48_ratio",
    "d49_d48_p4_ratio",
    "demand_d49_mean",
    "demand_d49_last",
]

GROUP_2_TEMPORAL: list[str] = [
    "time_slot",
    "is_day49",
    "is_peak",
    "is_night",
    "is_morning",
    "is_day",
    "sin_hour",
    "cos_hour",
    "sin_timeslot",
    "cos_timeslot",
    "sin_day",
    "cos_day",
    "time_slot_mean",
    "time_slot_std",
    "hour_mean",
    "hour_std",
    "day_x_time_slot_enc",
]

GROUP_3_SPATIAL: list[str] = [
    "geo_p3",
    "geo_p4",
    "geo_p5",
    "geo_p6",
    "lat",
    "lon",
    "geohash_enc",
    "geo_p4_enc",
    "geo_p6_enc",
    "geohash_x_time_slot_enc",
    "geohash_x_day_enc",
    "geohash_x_hour_enc",
    "geo_p4_x_time_slot_enc",
    "geo_p4_x_hour_enc",
    "geo_p6_x_time_slot_enc",
    "geohash_x_is_peak_enc",
    "geohash_mean",
    "geohash_std",
    "geohash_median",
    "geohash_max",
    "geohash_min",
    "geo_p4_mean",
    "geo_p4_std",
]

GROUP_4_WEATHER_ROAD: list[str] = [
    "Temperature",
    "RoadType",
    "NumberofLanes",
    "Weather",
    "road_lanes",
    "is_highway",
    "highway_hour",
    "highway_slot",
    "weather_temp",
    "lanes_sq",
    "lanes_temp",
    "temp_sq",
    "RoadType_mean",
    "NumberofLanes_mean",
    "NumberofLanes_std",
    "Weather_mean",
    "RoadType_x_time_slot_enc",
    "Weather_x_time_slot_enc",
    "Weather_x_hour_enc",
    "temp_bin",
]

# ``None`` is a sentinel — replaced with the full feature_cols list at runtime
FEATURE_GROUPS: dict[str, list[str] | None] = {
    "lag": GROUP_1_LAG,
    "temporal": GROUP_2_TEMPORAL,
    "spatial": GROUP_3_SPATIAL,
    "weather_road": GROUP_4_WEATHER_ROAD,
    "all": None,  # Replaced with full feature_cols at runtime
}

# ---------------------------------------------------------------------------
# Base model hyperparameters
# Moderately strong (800 trees) — intentionally weaker than the main pipeline
# so the meta-learner has room to combine diverse, non-overfit predictions.
# ---------------------------------------------------------------------------

BASE_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 800,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 1.0,  # Use ALL features within the group
    "reg_alpha": 0.1,
    "reg_lambda": 0.2,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_feature_disjoint_stacking(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str = "demand",
    n_folds: int = 5,
    seed: int = 42,
    d49_weight: float = 2.0,
    ridge_alpha: float = 1.0,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Run feature-disjoint stacking with Ridge meta-learner.

    Trains 5 LightGBM base models on disjoint feature groups using the
    SAME fold split, generates OOF predictions, and trains Ridge to
    combine them optimally.

    The ``"all"`` group uses the complete ``feature_cols`` list and acts as
    an anchor model that prevents the meta-learner from ignoring any feature.

    Args:
        train: Feature-engineered training DataFrame.  Must contain a ``day``
            column (used for Day-49 sample weighting) and all columns in
            ``feature_cols`` plus ``target``.
        test: Feature-engineered test DataFrame.  Must contain all columns
            in ``feature_cols``.
        feature_cols: Full ordered list of feature column names produced by
            the feature pipeline.
        target: Name of the target column.
        n_folds: Number of CV folds (same split applied to all base models).
        seed: Random seed for KFold split and base model ``random_state``.
        d49_weight: Sample weight multiplier for Day-49 rows.  Pass the
            Optuna-tuned value from ``train_pipeline.py`` when available.
        ridge_alpha: Ridge regularisation strength.  Values ≥ 1.0 are
            recommended to prevent meta-learner overfitting on OOF predictions.

    Returns:
        Tuple of:
            - test_preds: Final stacked test predictions, clipped to ``[0, 1]``.
            - meta_oof_r2: Meta-learner OOF R² score (float in ``[-∞, 1]``).
            - group_scores: Dict mapping group name → competition score
              (``max(0, 100 × R²)``).

    Raises:
        ValueError: If ``train`` is missing the ``day`` column required for
            Day-49 sample weighting.
    """
    if "day" not in train.columns:
        raise ValueError(
            "train DataFrame must contain a 'day' column for Day-49 "
            "sample weighting.  Found columns: "
            f"{list(train.columns)}"
        )

    y: np.ndarray = train[target].values
    n_train: int = len(train)
    n_test: int = len(test)

    # Resolve feature groups — replace None sentinel with full feature_cols,
    # and silently drop any column not present in the current dataset.
    groups: dict[str, list[str]] = {}
    for name, cols in FEATURE_GROUPS.items():
        if cols is None:
            groups[name] = feature_cols
        else:
            available = [c for c in cols if c in feature_cols]
            groups[name] = available

    n_groups: int = len(groups)
    logger.info(
        f"[stacking] Starting feature-disjoint stacking — {n_groups} groups, "
        f"{n_folds} folds, seed={seed}"
    )
    for name, cols in groups.items():
        logger.info(f"  [{name}] {len(cols)} features")

    # CRITICAL: Pre-compute fold indices ONCE — same for ALL base models.
    # Using different splits per model would misalign OOF predictions and
    # corrupt the meta-learner's training signal.
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_indices: list[tuple[np.ndarray, np.ndarray]] = list(kf.split(train))

    # Sample weights — Day-49 rows get d49_weight, all others get 1.0
    sample_weights: np.ndarray = np.where(
        train["day"].values == 49, d49_weight, 1.0
    )

    # Storage for meta-features
    meta_train: np.ndarray = np.zeros((n_train, n_groups), dtype=np.float64)
    meta_test: np.ndarray = np.zeros((n_test, n_groups), dtype=np.float64)
    group_scores: dict[str, float] = {}

    for g_idx, (group_name, group_cols) in enumerate(groups.items()):
        logger.info(
            f"[stacking] Group {g_idx + 1}/{n_groups}: '{group_name}' "
            f"({len(group_cols)} features)"
        )

        if len(group_cols) == 0:
            logger.warning(
                f"  [{group_name}] No features available in dataset — "
                "filling meta-column with zeros."
            )
            group_scores[group_name] = 0.0
            continue

        x_group: pd.DataFrame = train[group_cols]
        x_test_group: pd.DataFrame = test[group_cols]
        oof_preds: np.ndarray = np.zeros(n_train, dtype=np.float64)
        test_fold_preds: np.ndarray = np.zeros(n_test, dtype=np.float64)

        for fold_idx, (tr_idx, val_idx) in enumerate(fold_indices):
            # Override random_state per fold for determinism while keeping
            # the same tree structure across groups (same seed).
            fold_params: dict[str, Any] = {**BASE_PARAMS, "random_state": seed}

            model = lgb.LGBMRegressor(**fold_params)
            model.fit(
                x_group.iloc[tr_idx],
                y[tr_idx],
                sample_weight=sample_weights[tr_idx],
                eval_set=[(x_group.iloc[val_idx], y[val_idx])],
                callbacks=[
                    lgb.early_stopping(100, verbose=False),
                    lgb.log_evaluation(-1),
                ],
            )
            oof_preds[val_idx] = model.predict(x_group.iloc[val_idx])
            test_fold_preds += model.predict(x_test_group) / n_folds

        oof_preds = np.clip(oof_preds, 0.0, 1.0)
        test_fold_preds = np.clip(test_fold_preds, 0.0, 1.0)

        group_r2: float = float(r2_score(y, oof_preds))
        group_score: float = max(0.0, 100.0 * group_r2)
        group_scores[group_name] = group_score

        logger.info(
            f"  [{group_name}] OOF R²: {group_r2:.6f} "
            f"(score: {group_score:.2f})"
        )

        meta_train[:, g_idx] = oof_preds
        meta_test[:, g_idx] = test_fold_preds

    # ── Diagnostic: pairwise OOF correlations ────────────────────────────────
    corr_matrix: np.ndarray = np.corrcoef(meta_train.T)
    group_names: list[str] = list(groups.keys())
    logger.info("[stacking] OOF pairwise correlations:")
    for i in range(n_groups):
        for j in range(i + 1, n_groups):
            logger.info(
                f"  {group_names[i]} ↔ {group_names[j]}: "
                f"{corr_matrix[i, j]:.4f}"
            )

    # ── Train Ridge meta-learner ──────────────────────────────────────────────
    logger.info(
        f"[stacking] Training Ridge meta-learner (alpha={ridge_alpha})..."
    )
    meta_learner = Ridge(alpha=ridge_alpha, fit_intercept=True)
    meta_learner.fit(meta_train, y)

    meta_oof_preds: np.ndarray = np.clip(
        meta_learner.predict(meta_train), 0.0, 1.0
    )
    meta_oof_r2: float = float(r2_score(y, meta_oof_preds))
    meta_score: float = max(0.0, 100.0 * meta_oof_r2)

    coef_dict: dict[str, float] = dict(
        zip(group_names, meta_learner.coef_.tolist())
    )
    logger.info(f"[stacking] Ridge coefficients : {coef_dict}")
    logger.info(
        f"[stacking] Ridge intercept   : {meta_learner.intercept_:.6f}"
    )
    logger.info(
        f"[stacking] Meta-learner OOF R²: {meta_oof_r2:.6f} "
        f"(score: {meta_score:.2f})"
    )

    # ── Final test predictions ────────────────────────────────────────────────
    test_preds_final: np.ndarray = np.clip(
        meta_learner.predict(meta_test), 0.0, 1.0
    )

    logger.info(
        f"[stacking] Final predictions — "
        f"mean={test_preds_final.mean():.5f}  "
        f"std={test_preds_final.std():.5f}  "
        f"min={test_preds_final.min():.5f}  "
        f"max={test_preds_final.max():.5f}"
    )

    return test_preds_final, meta_oof_r2, group_scores
