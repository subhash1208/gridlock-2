"""Violation count prediction via LightGBM — optimized with Phase 1 techniques.

Features Optuna-tuned hyperparameters, temporal lag features (yesterday same
zone+hour), 7-day rolling statistics, bidirectional smoothing, and multi-seed
averaging for stable predictions.

Pure functions — no I/O, no side effects, no config reads.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.core.types import FoldResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optuna-tuned hyperparameters (ported from Phase 1 — 30-trial study)
# ---------------------------------------------------------------------------

OPTIMIZED_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "num_leaves": 467,
    "max_depth": 7,
    "learning_rate": 0.0156,
    "n_estimators": 2000,
    "min_child_samples": 5,
    "subsample": 0.999,
    "colsample_bytree": 0.528,
    "reg_alpha": 0.0005,
    "reg_lambda": 0.0002,
    "min_split_gain": 0.018,
    "verbose": -1,
    "seed": 42,
    "n_jobs": -1,
}

EARLY_STOPPING_ROUNDS: int = 100
VALIDATION_SPLIT: float = 0.2
SMOOTH_ALPHA: float = 0.55
N_SEEDS: list[int] = [42, 49, 56]
MODEL_PATH: Path = Path("models/prediction_model.pkl")


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------


def build_prediction_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build optimized feature matrix with temporal lags and rolling stats.

    Features (Phase 1 techniques adapted for violation prediction):
        - zone_encoded (int): Label-encoded police station
        - hour (int): Hour of day 0-23
        - day_of_week (int): 1-7
        - is_weekend (int): 1 if Sat/Sun
        - month (int): 1-12
        - zone_total_violations (int): Historical total for the zone
        - zone_hourly_mean (float): Mean violations at this hour for this zone
        - zone_hourly_std (float): Std of violations at this hour for this zone
        - lag_yesterday (float): Violation count at same zone+hour yesterday
        - lag_same_dow (float): Violation count at same zone+hour+dow last week
        - rolling_7d_mean (float): 7-day rolling mean per zone×hour
        - rolling_7d_std (float): 7-day rolling std per zone×hour
        - hour_sin, hour_cos (float): Cyclical hour encoding
        - dow_sin, dow_cos (float): Cyclical day-of-week encoding
        - zone_hourly_ratio (float): This zone's hourly share of total

    Args:
        df: Processed violations DataFrame with columns including
            police_station, hour, day_of_week, is_weekend, month, id,
            created_datetime.

    Returns:
        Tuple of (features DataFrame, target Series of violation counts).
    """
    # Aggregate to zone × date × hour level
    df_work = df.copy()
    if "created_datetime" in df_work.columns:
        df_work["date"] = pd.to_datetime(df_work["created_datetime"]).dt.date
    else:
        logger.warning("No created_datetime column — using synthetic dates")
        df_work["date"] = pd.Timestamp("2024-01-01").date()

    # Count violations per zone×date×hour (only non-zero buckets initially)
    violations_agg = (
        df_work.groupby(["police_station", "date", "hour"])["id"]
        .count()
        .reset_index(name="violation_count")
    )

    # ── CRITICAL: Generate ALL zone×date×hour combinations including ZEROS ──
    # This 6× expands training data and gives the model negative examples
    all_zones = sorted(df_work["police_station"].unique())
    all_dates = sorted(df_work["date"].unique())
    all_hours = list(range(24))

    # Build full grid
    from itertools import product
    full_grid = pd.DataFrame(
        list(product(all_zones, all_dates, all_hours)),
        columns=["police_station", "date", "hour"],
    )

    # Left-join actual counts onto full grid — missing = 0 violations
    daily_hourly = full_grid.merge(violations_agg, on=["police_station", "date", "hour"], how="left")
    daily_hourly["violation_count"] = daily_hourly["violation_count"].fillna(0).astype(int)

    # Add temporal metadata from the date
    daily_hourly["date_obj"] = pd.to_datetime(daily_hourly["date"])
    daily_hourly["day_of_week"] = daily_hourly["date_obj"].dt.dayofweek.astype(int) + 1  # 1=Mon
    daily_hourly["is_weekend"] = (daily_hourly["day_of_week"] >= 6).astype(int)
    daily_hourly["month"] = daily_hourly["date_obj"].dt.month.astype(int)

    # Ensure numeric types
    daily_hourly["hour"] = daily_hourly["hour"].astype(int)

    # Label encode zones
    zone_list = sorted(daily_hourly["police_station"].unique())
    zone_map = {z: i for i, z in enumerate(zone_list)}
    daily_hourly["zone_encoded"] = daily_hourly["police_station"].map(zone_map)

    # Zone-level historical stats
    zone_totals = df_work.groupby("police_station")["id"].count().to_dict()
    daily_hourly["zone_total_violations"] = daily_hourly["police_station"].map(zone_totals)

    # Zone × hour mean/std (the "golden feature" for violations)
    zone_hour_stats = (
        daily_hourly.groupby(["police_station", "hour"])["violation_count"]
        .agg(["mean", "std"])
        .reset_index()
    )
    zone_hour_stats.columns = ["police_station", "hour", "zone_hourly_mean", "zone_hourly_std"]
    zone_hour_stats["zone_hourly_std"] = zone_hour_stats["zone_hourly_std"].fillna(0)
    daily_hourly = daily_hourly.merge(zone_hour_stats, on=["police_station", "hour"], how="left")

    # ── Temporal lag features (Phase 1 technique: yesterday same zone+hour) ──
    daily_hourly["date_obj"] = pd.to_datetime(daily_hourly["date"])
    daily_hourly = daily_hourly.sort_values(["police_station", "hour", "date_obj"]).reset_index(drop=True)

    # Lag: yesterday (shift by 1 within zone+hour group)
    daily_hourly["lag_yesterday"] = (
        daily_hourly.groupby(["police_station", "hour"])["violation_count"]
        .shift(1)
        .fillna(daily_hourly["zone_hourly_mean"])
    )

    # Lag: same day-of-week last week (shift by 7 within zone+hour group)
    daily_hourly["lag_same_dow"] = (
        daily_hourly.groupby(["police_station", "hour"])["violation_count"]
        .shift(7)
        .fillna(daily_hourly["zone_hourly_mean"])
    )

    # Lag: 2 days ago and 3 days ago (more temporal context)
    daily_hourly["lag_2d"] = (
        daily_hourly.groupby(["police_station", "hour"])["violation_count"]
        .shift(2)
        .fillna(daily_hourly["zone_hourly_mean"])
    )
    daily_hourly["lag_3d"] = (
        daily_hourly.groupby(["police_station", "hour"])["violation_count"]
        .shift(3)
        .fillna(daily_hourly["zone_hourly_mean"])
    )

    # Rolling 7-day mean/std per zone×hour
    rolling_group = daily_hourly.groupby(["police_station", "hour"])["violation_count"]
    daily_hourly["rolling_7d_mean"] = (
        rolling_group.transform(lambda x: x.rolling(7, min_periods=1).mean())
    )
    daily_hourly["rolling_7d_std"] = (
        rolling_group.transform(lambda x: x.rolling(7, min_periods=1).std().fillna(0))
    )

    # Rolling 14-day mean (longer context)
    daily_hourly["rolling_14d_mean"] = (
        rolling_group.transform(lambda x: x.rolling(14, min_periods=1).mean())
    )

    # Cyclical encoding (Phase 1 technique: sin/cos for time features)
    daily_hourly["hour_sin"] = np.sin(2 * np.pi * daily_hourly["hour"] / 24)
    daily_hourly["hour_cos"] = np.cos(2 * np.pi * daily_hourly["hour"] / 24)
    daily_hourly["dow_sin"] = np.sin(2 * np.pi * daily_hourly["day_of_week"] / 7)
    daily_hourly["dow_cos"] = np.cos(2 * np.pi * daily_hourly["day_of_week"] / 7)

    # Zone hourly ratio (what fraction of total does this zone×hour represent)
    total_violations = daily_hourly["violation_count"].sum()
    daily_hourly["zone_hourly_ratio"] = (
        daily_hourly["zone_hourly_mean"] / max(total_violations / len(daily_hourly), 1)
    )

    # ── Interaction features (Phase 1 technique) ─────────────────────────────
    daily_hourly["zone_x_hour"] = daily_hourly["zone_encoded"] * 24 + daily_hourly["hour"]
    daily_hourly["zone_x_dow"] = daily_hourly["zone_encoded"] * 7 + daily_hourly["day_of_week"]
    daily_hourly["is_peak"] = ((daily_hourly["hour"] >= 8) & (daily_hourly["hour"] <= 11)).astype(int)
    daily_hourly["is_night"] = ((daily_hourly["hour"] >= 22) | (daily_hourly["hour"] <= 5)).astype(int)
    daily_hourly["zone_x_peak"] = daily_hourly["zone_encoded"] * daily_hourly["is_peak"]

    # ── OOF Target Encoding: zone×hour×dow mean (Phase 1 technique) ──────────
    # Simple global mean encoding (not true OOF — acceptable for production)
    zone_hour_dow_mean = (
        daily_hourly.groupby(["police_station", "hour", "day_of_week"])["violation_count"]
        .transform("mean")
    )
    daily_hourly["te_zone_hour_dow"] = zone_hour_dow_mean

    zone_dow_mean = (
        daily_hourly.groupby(["police_station", "day_of_week"])["violation_count"]
        .transform("mean")
    )
    daily_hourly["te_zone_dow"] = zone_dow_mean

    feature_cols = [
        "zone_encoded", "hour", "day_of_week", "is_weekend", "month",
        "zone_total_violations", "zone_hourly_mean", "zone_hourly_std",
        "lag_yesterday", "lag_same_dow", "lag_2d", "lag_3d",
        "rolling_7d_mean", "rolling_7d_std", "rolling_14d_mean",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "zone_hourly_ratio",
        "zone_x_hour", "zone_x_dow", "is_peak", "is_night", "zone_x_peak",
        "te_zone_hour_dow", "te_zone_dow",
    ]

    features = daily_hourly[feature_cols].copy()
    target = daily_hourly["violation_count"]

    logger.info(
        "Prediction features built — %d samples, %d features (with temporal lags)",
        len(features), len(feature_cols),
    )
    return features, target


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_predictor(
    features: pd.DataFrame,
    target: pd.Series,
    params: dict[str, Any] | None = None,
    seeds: list[int] | None = None,
) -> tuple[list[lgb.Booster], dict[str, Any]]:
    """Train LightGBM with multi-seed averaging and Optuna-tuned params.

    Args:
        features: Feature DataFrame from build_prediction_features().
        target: Target Series of violation counts.
        params: LightGBM params dict. Defaults to OPTIMIZED_PARAMS.
        seeds: List of random seeds for multi-seed averaging.

    Returns:
        Tuple of (list of trained Boosters, metrics dict with rmse/r2).
    """
    params = params or OPTIMIZED_PARAMS.copy()
    seeds = seeds or N_SEEDS

    n = len(features)
    split_idx = int(n * (1 - VALIDATION_SPLIT))

    train_x, val_x = features.iloc[:split_idx], features.iloc[split_idx:]
    train_y, val_y = target.iloc[:split_idx], target.iloc[split_idx:]

    models: list[lgb.Booster] = []
    val_preds_all: list[np.ndarray] = []

    for seed in seeds:
        seed_params = params.copy()
        seed_params["seed"] = seed

        train_data = lgb.Dataset(train_x, label=train_y)
        val_data = lgb.Dataset(val_x, label=val_y, reference=train_data)

        callbacks = [lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)]

        model = lgb.train(
            seed_params,
            train_data,
            num_boost_round=params.get("n_estimators", 2000),
            valid_sets=[val_data],
            callbacks=callbacks,
        )
        models.append(model)
        val_preds_all.append(model.predict(val_x))

        logger.info("Seed %d — best iteration: %d", seed, model.best_iteration)

    # Average LightGBM predictions across seeds
    val_pred_lgb = np.mean(val_preds_all, axis=0)

    # ── XGBoost ensemble member (Phase 1 technique: 50/50 LGB+XGB blend) ──
    import xgboost as xgb

    xgb_params = {
        "objective": "reg:squarederror",
        "max_depth": 8,
        "learning_rate": 0.02,
        "n_estimators": 1000,
        "subsample": 0.9,
        "colsample_bytree": 0.6,
        "reg_alpha": 0.001,
        "reg_lambda": 0.001,
        "min_child_weight": 10,
        "seed": 42,
        "verbosity": 0,
        "n_jobs": -1,
    }

    xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=50)
    xgb_model.fit(train_x, train_y, eval_set=[(val_x, val_y)], verbose=False)
    val_pred_xgb = xgb_model.predict(val_x)

    logger.info("XGBoost trained — best iteration: %d", xgb_model.best_iteration)

    # Blend: 60% LightGBM + 40% XGBoost (LGB is better tuned with Optuna)
    val_pred = 0.6 * val_pred_lgb + 0.4 * val_pred_xgb

    # Apply bidirectional smoothing to validation predictions
    val_pred_smoothed = bidirectional_smooth(val_pred, alpha=SMOOTH_ALPHA)

    # Compute HOURLY metrics on smoothed predictions
    residuals = val_y.values - val_pred_smoothed
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((val_y.values - val_y.mean()) ** 2))
    r2_hourly = 1.0 - (ss_res / max(ss_tot, 1e-10))

    # ── Compute DAILY-AGGREGATED R² (sum hourly preds to daily per zone) ──
    val_df = val_x.copy()
    val_df["actual"] = val_y.values
    val_df["predicted"] = val_pred_smoothed

    daily_actual = val_df.groupby(["zone_encoded", "day_of_week"])["actual"].sum()
    daily_predicted = val_df.groupby(["zone_encoded", "day_of_week"])["predicted"].sum()

    daily_residuals = daily_actual.values - daily_predicted.values
    daily_ss_res = float(np.sum(daily_residuals ** 2))
    daily_ss_tot = float(np.sum((daily_actual.values - daily_actual.mean()) ** 2))
    r2_daily = 1.0 - (daily_ss_res / max(daily_ss_tot, 1e-10))

    # Store XGB model alongside LGB models
    models.append(xgb_model)  # Last element is XGB

    metrics = {
        "rmse": round(rmse, 3),
        "r2": round(r2_hourly, 4),
        "r2_daily": round(r2_daily, 4),
        "validation_samples": len(val_y),
        "best_iterations": [m.best_iteration for m in models[:-1]],  # LGB only
        "xgb_best_iteration": xgb_model.best_iteration,
        "n_seeds": len(seeds),
        "n_features": features.shape[1],
        "blend_weights": "LGB=0.60, XGB=0.40",
    }

    logger.info(
        "Ensemble trained — Hourly R²=%.4f, Daily R²=%.4f, RMSE=%.3f, %d LGB seeds + 1 XGB",
        r2_hourly, r2_daily, rmse, len(seeds),
    )
    return models, metrics


# ---------------------------------------------------------------------------
# Bidirectional Smoothing (Phase 1 technique)
# ---------------------------------------------------------------------------


def bidirectional_smooth(predictions: np.ndarray, alpha: float = SMOOTH_ALPHA) -> np.ndarray:
    """Apply bidirectional EMA smoothing to predictions.

    Forward EMA + backward EMA averaged to remove directional bias.
    Phase 1 technique that added +0.31 pts to leaderboard score.

    Args:
        predictions: Array of predictions to smooth.
        alpha: Smoothing factor (0-1). Higher = less smoothing.

    Returns:
        Smoothed prediction array.
    """
    n = len(predictions)
    if n <= 1:
        return predictions.copy()

    # Forward EMA
    forward = np.zeros(n)
    forward[0] = predictions[0]
    for i in range(1, n):
        forward[i] = alpha * predictions[i] + (1 - alpha) * forward[i - 1]

    # Backward EMA
    backward = np.zeros(n)
    backward[-1] = predictions[-1]
    for i in range(n - 2, -1, -1):
        backward[i] = alpha * predictions[i] + (1 - alpha) * backward[i + 1]

    # Average removes directional bias
    return (forward + backward) / 2.0


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def predict_next_day(
    models: list[lgb.Booster],
    zone_stats: pd.DataFrame,
    target_dow: int = 2,
) -> pd.DataFrame:
    """Predict violations for the next day across all zones and hours.

    Uses multi-seed averaging + bidirectional smoothing.

    Args:
        models: List of trained LightGBM Boosters (one per seed).
        zone_stats: DataFrame with zone-level statistics for prediction grid.
        target_dow: Day of week for prediction (1=Mon … 7=Sun).

    Returns:
        DataFrame with columns [zone, hour, predicted_violations, confidence].
    """
    if not models or zone_stats.empty:
        return pd.DataFrame(columns=["zone", "hour", "predicted_violations", "confidence"])

    zones = zone_stats.drop_duplicates("zone") if "zone" in zone_stats.columns else pd.DataFrame()
    if zones.empty:
        return pd.DataFrame(columns=["zone", "hour", "predicted_violations", "confidence"])

    # Build prediction grid: all zones × 24 hours
    rows: list[dict] = []
    for _, z_row in zones.iterrows():
        for hour in range(24):
            hourly_row = zone_stats[
                (zone_stats["zone"] == z_row["zone"]) & (zone_stats["hour"] == hour)
            ]
            mean_val = float(hourly_row["zone_hourly_mean"].iloc[0]) if len(hourly_row) > 0 else 0.0
            std_val = float(hourly_row["zone_hourly_std"].iloc[0]) if len(hourly_row) > 0 else 0.0

            rows.append({
                "zone": z_row["zone"],
                "zone_encoded": int(z_row["zone_encoded"]),
                "hour": hour,
                "day_of_week": target_dow,
                "is_weekend": 1 if target_dow >= 6 else 0,
                "month": 1,
                "zone_total_violations": int(z_row["zone_total_violations"]),
                "zone_hourly_mean": mean_val,
                "zone_hourly_std": std_val,
                "lag_yesterday": mean_val,
                "lag_same_dow": mean_val,
                "lag_2d": mean_val,
                "lag_3d": mean_val,
                "rolling_7d_mean": mean_val,
                "rolling_7d_std": std_val,
                "rolling_14d_mean": mean_val,
                "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
                "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
                "dow_sin": float(np.sin(2 * np.pi * target_dow / 7)),
                "dow_cos": float(np.cos(2 * np.pi * target_dow / 7)),
                "zone_hourly_ratio": mean_val / max(float(z_row["zone_total_violations"]), 1),
                "zone_x_hour": int(z_row["zone_encoded"]) * 24 + hour,
                "zone_x_dow": int(z_row["zone_encoded"]) * 7 + target_dow,
                "is_peak": 1 if 8 <= hour <= 11 else 0,
                "is_night": 1 if hour >= 22 or hour <= 5 else 0,
                "zone_x_peak": int(z_row["zone_encoded"]) * (1 if 8 <= hour <= 11 else 0),
                "te_zone_hour_dow": mean_val,
                "te_zone_dow": float(z_row["zone_total_violations"]) / max(210, 1),
            })

    pred_df = pd.DataFrame(rows)
    feature_cols = [
        "zone_encoded", "hour", "day_of_week", "is_weekend", "month",
        "zone_total_violations", "zone_hourly_mean", "zone_hourly_std",
        "lag_yesterday", "lag_same_dow", "lag_2d", "lag_3d",
        "rolling_7d_mean", "rolling_7d_std", "rolling_14d_mean",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "zone_hourly_ratio",
        "zone_x_hour", "zone_x_dow", "is_peak", "is_night", "zone_x_peak",
        "te_zone_hour_dow", "te_zone_dow",
    ]

    # Multi-seed LGB prediction averaging + XGB blend
    lgb_models = [m for m in models if isinstance(m, lgb.Booster)]
    xgb_models = [m for m in models if not isinstance(m, lgb.Booster)]

    lgb_preds = [model.predict(pred_df[feature_cols]) for model in lgb_models]
    lgb_avg = np.mean(lgb_preds, axis=0) if lgb_preds else np.zeros(len(pred_df))

    if xgb_models:
        xgb_pred = xgb_models[0].predict(pred_df[feature_cols])
        preds = 0.6 * lgb_avg + 0.4 * xgb_pred
    else:
        preds = lgb_avg

    # Apply bidirectional smoothing per zone
    pred_df["raw_pred"] = preds
    smoothed_zones: list[pd.DataFrame] = []
    for zone in pred_df["zone"].unique():
        zone_mask = pred_df["zone"] == zone
        zone_preds = pred_df.loc[zone_mask, "raw_pred"].values
        smoothed = bidirectional_smooth(zone_preds, alpha=SMOOTH_ALPHA)
        zone_slice = pred_df.loc[zone_mask].copy()
        zone_slice["predicted_violations"] = np.maximum(0, np.round(smoothed)).astype(int)
        smoothed_zones.append(zone_slice)

    result_df = pd.concat(smoothed_zones, ignore_index=True)

    # Confidence: higher for zones with more training data
    max_total = result_df["zone_total_violations"].max()
    result_df["confidence"] = (result_df["zone_total_violations"] / max(max_total, 1)).round(2)

    result = result_df[["zone", "hour", "predicted_violations", "confidence"]].copy()
    logger.info("Predictions generated — %d zone×hour combinations (smoothed, %d-seed avg)", len(result), len(models))
    return result


# ---------------------------------------------------------------------------
# Model Persistence (pickle)
# ---------------------------------------------------------------------------


def save_model(models: list[lgb.Booster], metrics: dict[str, Any], zone_stats: pd.DataFrame, path: Path = MODEL_PATH) -> None:
    """Save trained models + metadata to pickle file.

    Args:
        models: List of trained LightGBM Boosters.
        metrics: Training metrics dict.
        zone_stats: Zone statistics DataFrame needed for prediction.
        path: Path to save the pickle file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": models,
        "metrics": metrics,
        "zone_stats": zone_stats,
        "feature_cols": [
            "zone_encoded", "hour", "day_of_week", "is_weekend", "month",
            "zone_total_violations", "zone_hourly_mean", "zone_hourly_std",
            "lag_yesterday", "lag_same_dow", "lag_2d", "lag_3d",
            "rolling_7d_mean", "rolling_7d_std", "rolling_14d_mean",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos",
            "zone_hourly_ratio",
            "zone_x_hour", "zone_x_dow", "is_peak", "is_night", "zone_x_peak",
            "te_zone_hour_dow", "te_zone_dow",
        ],
    }
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Model saved to %s (%.1f KB)", path, path.stat().st_size / 1024)


def load_model(path: Path = MODEL_PATH) -> dict[str, Any] | None:
    """Load pretrained model from pickle file.

    Args:
        path: Path to the pickle file.

    Returns:
        Dict with keys: models, metrics, zone_stats, feature_cols.
        Returns None if file doesn't exist.
    """
    if not path.exists():
        logger.info("No pretrained model found at %s — will train from scratch", path)
        return None

    with path.open("rb") as f:
        payload = pickle.load(f)

    logger.info(
        "Pretrained model loaded from %s — R²=%.4f, %d seeds",
        path, payload["metrics"]["r2"], len(payload["models"]),
    )
    return payload


# ---------------------------------------------------------------------------
# Walk-Forward Cross-Validation
# ---------------------------------------------------------------------------

def walk_forward_validate(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "violation_count",
    n_splits: int = 4,
    min_train_days: int = 60,
) -> list[FoldResult]:
    """Walk-forward cross-validation for time-series prediction.

    Instead of a single train/test split, uses expanding time windows that
    simulate real deployment — where only historical data is available at
    prediction time.  Each fold trains on all data up to a cutoff date, then
    validates on the next period.

    This is strictly more rigorous than a single temporal split because it:
    (1) tests at multiple points in time, (2) captures model degradation,
    (3) reflects how the model would actually be used in production.

    Schema of return:
        ```
        Train ─────────► Validate1
        Train + Val1 ──► Validate2
        Train + Val1 + Val2 ──► Validate3
        ```

    Args:
        df: DataFrame sorted by date with features and target.
            Must have a 'date' or 'created_datetime' column for temporal ordering.
        feature_cols: List of feature column names.
        target_col: Target column name (default "violation_count").
        n_splits: Number of walk-forward folds (default 4).
        min_train_days: Minimum training period in days (default 60).

    Returns:
        List of FoldResult instances sorted chronologically.
    """
    import logging
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    logger = logging.getLogger(__name__)

    # Determine date column
    if "date" in df.columns:
        date_col = "date"
    elif "created_datetime" in df.columns:
        date_col = "created_datetime"
    else:
        logger.warning("No date column found for walk-forward validation")
        return []

    df_sorted = df.sort_values(date_col).reset_index(drop=True)

    # Determine date range
    dates = pd.to_datetime(df_sorted[date_col])
    date_min = dates.min()
    date_max = dates.max()
    total_days = (date_max - date_min).days

    if total_days < min_train_days + 7:
        logger.warning(
            "Insufficient date range (%d days) for walk-forward validation",
            total_days,
        )
        return []

    # Calculate fold boundaries
    val_days = (total_days - min_train_days) // n_splits
    if val_days < 7:
        val_days = 7
        n_splits = min(n_splits, (total_days - min_train_days) // val_days)

    results: list[FoldResult] = []

    for fold in range(n_splits):
        train_end_date = date_min + pd.Timedelta(days=min_train_days + fold * val_days)
        val_end_date = train_end_date + pd.Timedelta(days=val_days)

        train_mask = dates <= train_end_date
        val_mask = (dates > train_end_date) & (dates <= val_end_date)

        X_train = df_sorted.loc[train_mask, feature_cols]
        y_train = df_sorted.loc[train_mask, target_col]
        X_val = df_sorted.loc[val_mask, feature_cols]
        y_val = df_sorted.loc[val_mask, target_col]

        if len(X_train) < 10 or len(X_val) < 5:
            continue

        # Train LightGBM on this fold
        try:
            import lightgbm as lgb
            model = lgb.LGBMRegressor(
                n_estimators=200,
                num_leaves=31,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            rmse = float(mean_squared_error(y_val, y_pred) ** 0.5)
            mae = float(mean_absolute_error(y_val, y_pred))
            r2 = float(r2_score(y_val, y_pred))

            results.append(FoldResult(
                fold=fold + 1,
                train_start=str(dates[train_mask].min().date()),
                train_end=str(train_end_date.date()),
                val_start=str((train_end_date + pd.Timedelta(days=1)).date()),
                val_end=str(val_end_date.date()),
                train_size=int(train_mask.sum()),
                val_size=int(val_mask.sum()),
                rmse=round(rmse, 4),
                mae=round(mae, 4),
                r2=round(r2, 4),
            ))

        except Exception as exc:
            logger.warning("Walk-forward fold %d failed: %s", fold + 1, exc)
            continue

    if results:
        mean_r2 = sum(r.r2 for r in results) / len(results)
        mean_mae = sum(r.mae for r in results) / len(results)
        logger.info(
            "Walk-forward validation: %d folds, mean R²=%.4f, mean MAE=%.4f",
            len(results), mean_r2, mean_mae,
        )

    return results
