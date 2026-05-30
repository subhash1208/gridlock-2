"""Advanced feature engineering for Flipkart Gridlock 2.0 demand prediction.

Competitive-intelligence-driven features targeting 93+ leaderboard score:
  - Geohash prefix features for neighbourhood-level spatial signal
    (lat/lon decode disabled — synthetic geohashes map to Indonesia, not Bengaluru)
  - Neighbor demand mean via base-32 prefix approximation
  - Demand ratio features (geohash and hour ratios vs global mean)
  - Peak hour binary flags (morning peak, evening peak, night, midday)
  - Fold-wise target encoding with Bayesian smoothing (zero leakage)
  - Per-location aggregate statistics (geohash × hour explains 94.8% variance)
  - Temperature imputation via hierarchical group medians
"""

import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Standard base-32 alphabet used by the geohash spec
_GEOHASH_BASE32: str = "0123456789bcdefghjkmnpqrstuvwxyz"
_GEOHASH_DECODE_MAP: dict[str, int] = {ch: i for i, ch in enumerate(_GEOHASH_BASE32)}

# Bayesian smoothing — minimum samples before trusting a group mean
_MIN_SAMPLES_LEAF: int = 10


# ---------------------------------------------------------------------------
# 1. Geohash decoding
# ---------------------------------------------------------------------------

def _decode_geohash_single(geohash_str: str) -> tuple[float, float]:
    """Decode a single geohash string to (latitude, longitude) centre point.

    Implements the standard geohash decoding algorithm:
    bits are interleaved as lon-bit, lat-bit, lon-bit, lat-bit, …

    Args:
        geohash_str: A geohash string (e.g. 'tdr1w').

    Returns:
        Tuple of (latitude, longitude) as floats representing the cell centre.

    Raises:
        ValueError: If the geohash string contains an invalid character.
    """
    lat_min, lat_max = -90.0, 90.0
    lon_min, lon_max = -180.0, 180.0
    is_lon = True  # first bit is longitude

    for char in geohash_str.lower():
        if char not in _GEOHASH_DECODE_MAP:
            raise ValueError(f"Invalid geohash character: '{char}'")
        bits = _GEOHASH_DECODE_MAP[char]
        # Each base-32 character encodes 5 bits
        for shift in range(4, -1, -1):
            bit = (bits >> shift) & 1
            if is_lon:
                mid = (lon_min + lon_max) / 2.0
                if bit:
                    lon_min = mid
                else:
                    lon_max = mid
            else:
                mid = (lat_min + lat_max) / 2.0
                if bit:
                    lat_min = mid
                else:
                    lat_max = mid
            is_lon = not is_lon

    lat = (lat_min + lat_max) / 2.0
    lon = (lon_min + lon_max) / 2.0
    return lat, lon


def decode_geohash(df: pd.DataFrame) -> pd.DataFrame:
    """Decode geohash strings to approximate latitude and longitude columns.

    Adds two new columns — ``lat`` and ``lon`` — representing the centre
    point of each geohash cell. Rows with null or invalid geohash values
    receive NaN for both coordinates.

    Args:
        df: DataFrame containing a ``geohash`` column.

    Returns:
        DataFrame copy with ``lat`` and ``lon`` columns appended.
    """
    out = df.copy()

    lats: list[float | None] = []
    lons: list[float | None] = []

    for gh in out["geohash"]:
        if pd.isna(gh) or not isinstance(gh, str) or gh.strip() == "":
            lats.append(float("nan"))
            lons.append(float("nan"))
            continue
        try:
            lat, lon = _decode_geohash_single(gh.strip())
            lats.append(lat)
            lons.append(lon)
        except ValueError as exc:
            logger.warning(f"Could not decode geohash '{gh}': {exc}")
            lats.append(float("nan"))
            lons.append(float("nan"))

    out["lat"] = lats
    out["lon"] = lons

    n_decoded = out["lat"].notna().sum()
    logger.info(f"decode_geohash: decoded {n_decoded}/{len(out)} rows successfully")
    return out


# ---------------------------------------------------------------------------
# 2. Geohash prefix features
# ---------------------------------------------------------------------------

def add_geohash_prefix_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract coarser geohash prefix strings as neighbourhood-level features.

    Adds ``geohash_prefix_4`` (first 4 chars) and ``geohash_prefix_5``
    (first 5 chars). Shorter prefixes cover larger geographic areas and act
    as fallback grouping keys for sparse geohashes.

    Args:
        df: DataFrame containing a ``geohash`` or ``geohash_raw`` column.

    Returns:
        DataFrame copy with ``geohash_prefix_4`` and ``geohash_prefix_5``
        columns appended.
    """
    out = df.copy()
    # Use geohash_raw (string) if available, otherwise geohash
    gh_col = "geohash_raw" if "geohash_raw" in out.columns else "geohash"
    gh = out[gh_col].astype(str)
    out["geohash_prefix_4"] = gh.str[:4]
    out["geohash_prefix_5"] = gh.str[:5]
    logger.info("add_geohash_prefix_features: added geohash_prefix_4, geohash_prefix_5")
    return out


# ---------------------------------------------------------------------------
# 3. Fold-wise target encoding with Bayesian smoothing
# ---------------------------------------------------------------------------

def _bayesian_smooth(
    group_mean: pd.Series,
    group_count: pd.Series,
    global_mean: float,
    min_samples_leaf: int = _MIN_SAMPLES_LEAF,
) -> pd.Series:
    """Apply Bayesian (count-based) smoothing to group target means.

    Formula:
        smoothed = (count * mean + min_samples_leaf * global_mean)
                   / (count + min_samples_leaf)

    Args:
        group_mean: Series of per-group target means.
        group_count: Series of per-group observation counts.
        global_mean: Global mean of the target across all training rows.
        min_samples_leaf: Smoothing strength; higher → pulls toward global mean.

    Returns:
        Series of smoothed target encoding values.
    """
    return (group_count * group_mean + min_samples_leaf * global_mean) / (
        group_count + min_samples_leaf
    )


def add_target_encoding(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    group_cols: list[str],
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add fold-wise target-encoded columns to train and test DataFrames.

    For training rows the encoding is computed out-of-fold to prevent target
    leakage. For test rows the full training mean is used (no leakage risk).
    Bayesian smoothing is applied to handle sparse groups.

    The following group combinations are encoded:
      - ``geohash`` alone
      - ``geohash`` × ``hour`` (golden combination per competitive intel)
      - ``RoadType`` × ``hour``
      - ``geohash_prefix_4`` × ``hour`` (fallback for sparse geohashes)

    Args:
        train_df: Training DataFrame. Must contain ``target_col`` and all
            columns referenced in ``group_cols``.
        test_df: Test DataFrame. Must contain all columns in ``group_cols``.
        target_col: Name of the target column (e.g. ``'demand'``).
        group_cols: List of column names that define the encoding group.
        n_folds: Number of cross-validation folds for out-of-fold encoding.
        seed: Random seed for fold splitting (must match training seed).

    Returns:
        Tuple of (train_df_with_encoding, test_df_with_encoding). Input
        DataFrames are not modified.
    """
    train_out = train_df.copy()
    test_out = test_df.copy()

    enc_col = "te_" + "_x_".join(group_cols)
    global_mean: float = float(train_out[target_col].mean())

    # --- Out-of-fold encoding for training set ----------------------------
    train_out[enc_col] = float("nan")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(train_out)):
        fold_train = train_out.iloc[train_idx]
        fold_val = train_out.iloc[val_idx]

        stats = (
            fold_train.groupby(group_cols)[target_col]
            .agg(["mean", "count"])
            .reset_index()
        )
        stats.columns = list(group_cols) + ["_mean", "_count"]
        stats[enc_col] = _bayesian_smooth(
            stats["_mean"], stats["_count"], global_mean
        )
        stats = stats.drop(columns=["_mean", "_count"])

        fold_val_merged = fold_val[group_cols].merge(stats, on=group_cols, how="left")
        fold_val_merged[enc_col] = fold_val_merged[enc_col].fillna(global_mean)

        train_out.iloc[val_idx, train_out.columns.get_loc(enc_col)] = (
            fold_val_merged[enc_col].values
        )

    logger.info(
        f"add_target_encoding: fold-wise encoding '{enc_col}' done "
        f"({n_folds} folds, seed={seed})"
    )

    # --- Full-train encoding for test set ---------------------------------
    full_stats = (
        train_df.groupby(group_cols)[target_col]
        .agg(["mean", "count"])
        .reset_index()
    )
    full_stats.columns = list(group_cols) + ["_mean", "_count"]
    full_stats[enc_col] = _bayesian_smooth(
        full_stats["_mean"], full_stats["_count"], global_mean
    )
    full_stats = full_stats.drop(columns=["_mean", "_count"])

    test_out = test_out.merge(full_stats, on=group_cols, how="left")
    n_missing_test = test_out[enc_col].isnull().sum()
    if n_missing_test > 0:
        logger.warning(
            f"add_target_encoding: {n_missing_test} test rows had unseen "
            f"group '{enc_col}' — filling with global mean {global_mean:.6f}"
        )
    test_out[enc_col] = test_out[enc_col].fillna(global_mean)

    return train_out, test_out


def _apply_all_target_encodings(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    n_folds: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply target encoding for all competitive-intel group combinations.

    Encodes:
      - geohash alone
      - geohash × hour (golden feature)
      - RoadType × hour
      - geohash_prefix_4 × hour (sparse fallback)

    Args:
        train_df: Training DataFrame with ``hour`` column already present.
        test_df: Test DataFrame with ``hour`` column already present.
        target_col: Name of the target column.
        n_folds: Number of CV folds.
        seed: Random seed.

    Returns:
        Tuple of (encoded_train_df, encoded_test_df).
    """
    encoding_groups: list[list[str]] = [
        ["geohash"],
        ["geohash", "hour"],
        ["RoadType", "hour"],
        ["geohash_prefix_4", "hour"],
    ]

    for group_cols in encoding_groups:
        # Skip if any required column is absent
        missing = [c for c in group_cols if c not in train_df.columns]
        if missing:
            logger.warning(
                f"_apply_all_target_encodings: skipping group {group_cols} "
                f"— missing columns: {missing}"
            )
            continue
        train_df, test_df = add_target_encoding(
            train_df, test_df, target_col, group_cols, n_folds=n_folds, seed=seed
        )

    return train_df, test_df


# ---------------------------------------------------------------------------
# 4. Aggregate statistics
# ---------------------------------------------------------------------------

def add_aggregate_stats(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add demand aggregate statistics as features.

    All statistics are computed from the training set only and then joined
    onto both train and test to prevent leakage.

    Features added:
      - Per geohash: ``gh_demand_mean``, ``gh_demand_std``, ``gh_demand_median``
      - Per (geohash, hour): ``gh_hr_demand_mean``, ``gh_hr_demand_std``,
        ``gh_hr_demand_count``
      - Per (geohash_prefix_4, hour): ``gh4_hr_demand_mean``,
        ``gh4_hr_demand_std``
      - Per hour: ``hr_demand_mean`` (global hourly pattern)
      - Per day: ``day_demand_mean`` (daily pattern)

    Args:
        train_df: Training DataFrame. Must contain ``demand``, ``geohash``,
            ``hour``, ``geohash_prefix_4``, and ``day`` columns.
        test_df: Test DataFrame. Must contain the same grouping columns
            (except ``demand``).

    Returns:
        Tuple of (train_df_with_stats, test_df_with_stats). Input DataFrames
        are not modified.
    """
    train_out = train_df.copy()
    test_out = test_df.copy()

    # --- Per geohash -------------------------------------------------------
    gh_stats = (
        train_df.groupby("geohash")["demand"]
        .agg(gh_demand_mean="mean", gh_demand_std="std", gh_demand_median="median")
        .reset_index()
    )
    train_out = train_out.merge(gh_stats, on="geohash", how="left")
    test_out = test_out.merge(gh_stats, on="geohash", how="left")
    logger.debug("add_aggregate_stats: added per-geohash stats")

    # --- Per (geohash, hour) -----------------------------------------------
    gh_hr_stats = (
        train_df.groupby(["geohash", "hour"])["demand"]
        .agg(
            gh_hr_demand_mean="mean",
            gh_hr_demand_std="std",
            gh_hr_demand_count="count",
        )
        .reset_index()
    )
    train_out = train_out.merge(gh_hr_stats, on=["geohash", "hour"], how="left")
    test_out = test_out.merge(gh_hr_stats, on=["geohash", "hour"], how="left")
    logger.debug("add_aggregate_stats: added per-(geohash, hour) stats")

    # --- Per (geohash_prefix_4, hour) — fallback for sparse geohashes ------
    gh4_hr_stats = (
        train_df.groupby(["geohash_prefix_4", "hour"])["demand"]
        .agg(gh4_hr_demand_mean="mean", gh4_hr_demand_std="std")
        .reset_index()
    )
    train_out = train_out.merge(
        gh4_hr_stats, on=["geohash_prefix_4", "hour"], how="left"
    )
    test_out = test_out.merge(
        gh4_hr_stats, on=["geohash_prefix_4", "hour"], how="left"
    )
    logger.debug("add_aggregate_stats: added per-(geohash_prefix_4, hour) stats")

    # --- Per hour (global hourly pattern) ----------------------------------
    hr_stats = (
        train_df.groupby("hour")["demand"]
        .agg(hr_demand_mean="mean")
        .reset_index()
    )
    train_out = train_out.merge(hr_stats, on="hour", how="left")
    test_out = test_out.merge(hr_stats, on="hour", how="left")
    logger.debug("add_aggregate_stats: added per-hour stats")

    # --- Per day (daily pattern) -------------------------------------------
    day_stats = (
        train_df.groupby("day")["demand"]
        .agg(day_demand_mean="mean")
        .reset_index()
    )
    train_out = train_out.merge(day_stats, on="day", how="left")
    # Test is Day 49 — not in training; fill with global mean
    test_out = test_out.merge(day_stats, on="day", how="left")
    global_day_mean = float(train_df["demand"].mean())
    test_out["day_demand_mean"] = test_out["day_demand_mean"].fillna(global_day_mean)
    logger.debug("add_aggregate_stats: added per-day stats")

    # Fill any remaining NaNs in std columns (single-member groups → NaN std)
    std_cols = [
        c for c in train_out.columns
        if c.endswith("_std") and c not in train_df.columns
    ]
    for col in std_cols:
        fill_val = float(train_out[col].median()) if train_out[col].notna().any() else 0.0
        train_out[col] = train_out[col].fillna(fill_val)
        test_out[col] = test_out[col].fillna(fill_val)

    logger.info(
        f"add_aggregate_stats: complete — "
        f"train {train_out.shape}, test {test_out.shape}"
    )
    return train_out, test_out


# ---------------------------------------------------------------------------
# 5. Temperature imputation
# ---------------------------------------------------------------------------

def impute_temperature(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute missing Temperature values using hierarchical group medians.

    Imputation hierarchy (most specific → least specific):
      1. Median of (geohash_prefix_4, day) group
      2. Median of geohash_prefix_4 group
      3. Global median across all training rows

    All medians are computed from the training set only and applied to both
    train and test to prevent leakage.

    Args:
        train_df: Training DataFrame. Must contain ``Temperature``,
            ``geohash_prefix_4``, and ``day`` columns.
        test_df: Test DataFrame. Must contain ``geohash_prefix_4`` and
            ``day`` columns.

    Returns:
        Tuple of (imputed_train_df, imputed_test_df). Input DataFrames are
        not modified.
    """
    train_out = train_df.copy()
    test_out = test_df.copy()

    # Level 1: (geohash_prefix_4, day) median
    gh4_day_median = (
        train_df.groupby(["geohash_prefix_4", "day"])["Temperature"]
        .median()
        .reset_index()
        .rename(columns={"Temperature": "_temp_gh4_day"})
    )

    # Level 2: geohash_prefix_4 median
    gh4_median = (
        train_df.groupby("geohash_prefix_4")["Temperature"]
        .median()
        .reset_index()
        .rename(columns={"Temperature": "_temp_gh4"})
    )

    # Level 3: global median
    global_median: float = float(train_df["Temperature"].median())
    logger.info(
        f"impute_temperature: global median = {global_median:.4f}, "
        f"train NaN count = {train_df['Temperature'].isnull().sum()}, "
        f"test NaN count = {test_df['Temperature'].isnull().sum()}"
    )

    def _impute(df: pd.DataFrame) -> pd.DataFrame:
        """Apply the three-level imputation to a single DataFrame."""
        df = df.merge(gh4_day_median, on=["geohash_prefix_4", "day"], how="left")
        df = df.merge(gh4_median, on="geohash_prefix_4", how="left")

        mask_nan = df["Temperature"].isnull()
        # Level 1 fill
        df.loc[mask_nan, "Temperature"] = df.loc[mask_nan, "_temp_gh4_day"]
        # Level 2 fill for still-missing
        mask_nan = df["Temperature"].isnull()
        df.loc[mask_nan, "Temperature"] = df.loc[mask_nan, "_temp_gh4"]
        # Level 3 fill for still-missing
        df["Temperature"] = df["Temperature"].fillna(global_median)

        df = df.drop(columns=["_temp_gh4_day", "_temp_gh4"])
        return df

    train_out = _impute(train_out)
    test_out = _impute(test_out)

    remaining_train = train_out["Temperature"].isnull().sum()
    remaining_test = test_out["Temperature"].isnull().sum()
    if remaining_train > 0 or remaining_test > 0:
        logger.warning(
            f"impute_temperature: {remaining_train} train / "
            f"{remaining_test} test NaNs remain after imputation"
        )
    else:
        logger.info("impute_temperature: all Temperature NaNs resolved")

    return train_out, test_out


# ---------------------------------------------------------------------------
# Helper: extract hour from timestamp
# ---------------------------------------------------------------------------

def _add_hour_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add an integer ``hour`` column parsed from the ``timestamp`` column.

    Handles the 'H:MM' format used in the dataset (e.g. '0:0', '14:30').

    Args:
        df: DataFrame with a ``timestamp`` column.

    Returns:
        DataFrame copy with ``hour`` column added (integer 0–23).
    """
    if "hour" in df.columns:
        return df
    out = df.copy()
    out["hour"] = out["timestamp"].apply(
        lambda ts: int(str(ts).strip().split(":")[0])
    )
    return out


# ---------------------------------------------------------------------------
# 3.5. Geohash prefix demand statistics
# ---------------------------------------------------------------------------

def add_geohash_prefix_stats(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add geohash prefix demand statistics at multiple hierarchy levels.

    For each prefix level (3, 4, 5), computes mean, std, and count of demand
    from training data. These features have near-zero NaN and are stable
    across days, providing a strong spatial signal at coarser granularities.

    Features added (per prefix level p in {3, 4, 5}):
        - ``geohash_prefixP``: prefix string column (used as merge key)
        - ``prefixP_demand_mean``: mean demand for that prefix region
        - ``prefixP_demand_std``: std of demand for that prefix region
        - ``prefixP_demand_count``: number of training rows in that prefix

    Args:
        train_df: Training DataFrame with geohash and demand columns.
        test_df: Test DataFrame with geohash column.

    Returns:
        Tuple of (train_df, test_df) with prefix stats added.
    """
    train_out = train_df.copy()
    test_out = test_df.copy()

    # Use geohash_raw (string) if available, otherwise geohash
    gh_col = "geohash_raw" if "geohash_raw" in train_out.columns else "geohash"

    for prefix_len in [3, 4, 5]:
        col = f"geohash_prefix{prefix_len}"
        train_out[col] = train_out[gh_col].astype(str).str[:prefix_len]
        test_out[col] = test_out[gh_col].astype(str).str[:prefix_len]

        stats = (
            train_df.assign(**{col: train_df[gh_col].astype(str).str[:prefix_len]})
            .groupby(col)["demand"]
            .agg(
                **{
                    f"prefix{prefix_len}_demand_mean": "mean",
                    f"prefix{prefix_len}_demand_std": "std",
                    f"prefix{prefix_len}_demand_count": "count",
                }
            )
            .reset_index()
        )

        train_out = train_out.merge(stats, on=col, how="left")
        test_out = test_out.merge(stats, on=col, how="left")

        # Fill NaN std (single-member groups produce NaN std)
        std_col = f"prefix{prefix_len}_demand_std"
        fill_val = (
            float(train_out[std_col].median())
            if train_out[std_col].notna().any()
            else 0.0
        )
        train_out[std_col] = train_out[std_col].fillna(fill_val)
        test_out[std_col] = test_out[std_col].fillna(fill_val)

    logger.info(
        "add_geohash_prefix_stats: added prefix3/4/5 demand mean/std/count"
    )
    return train_out, test_out


# ---------------------------------------------------------------------------
# 8.5. Interaction features
# ---------------------------------------------------------------------------

def add_interaction_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add interaction features between lag and time/spatial features.

    These capture how demand patterns vary by time of day and location type,
    providing the model with multiplicative signals that linear combinations
    of individual features cannot express.

    Features added (when source columns are present):
        - ``lag_x_hour_sin``: demand_lag_day48 × hour_sin
        - ``lag_x_hour_cos``: demand_lag_day48 × hour_cos
        - ``lag_ratio_to_gh_mean``: demand_lag_day48 / (gh_demand_mean + ε)
        - ``lanes_x_morning_peak``: NumberofLanes × is_morning_peak
        - ``lanes_x_evening_peak``: NumberofLanes × is_evening_peak

    Args:
        train_df: Training DataFrame with lag and time features.
        test_df: Test DataFrame with lag and time features.

    Returns:
        Tuple of (train_df, test_df) with interaction features added.
    """
    train_out = train_df.copy()
    test_out = test_df.copy()

    for df in [train_out, test_out]:
        # Lag × cyclical time interactions
        if "demand_lag_day48" in df.columns and "hour_sin" in df.columns:
            df["lag_x_hour_sin"] = df["demand_lag_day48"] * df["hour_sin"]
            df["lag_x_hour_cos"] = df["demand_lag_day48"] * df["hour_cos"]

        # Lag ratio to geohash mean (relative demand signal)
        if "demand_lag_day48" in df.columns and "gh_demand_mean" in df.columns:
            df["lag_ratio_to_gh_mean"] = (
                df["demand_lag_day48"] / (df["gh_demand_mean"] + 1e-8)
            )

        # NumberofLanes × peak flag interactions
        if "NumberofLanes" in df.columns and "is_morning_peak" in df.columns:
            df["lanes_x_morning_peak"] = (
                df["NumberofLanes"] * df["is_morning_peak"]
            )
            df["lanes_x_evening_peak"] = (
                df["NumberofLanes"] * df["is_evening_peak"]
            )

    logger.info(
        "add_interaction_features: added lag×time, lag_ratio, lanes×peak features"
    )
    return train_out, test_out


# ---------------------------------------------------------------------------
# 6. Neighbor demand features
# ---------------------------------------------------------------------------

def add_neighbor_demand_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add mean demand of approximate neighboring geohash cells.

    Uses prefix-based approximation (last character ±1 in base32 alphabet)
    since the dataset geohashes are synthetic and python-geohash won't
    produce meaningful geographic neighbors.

    Args:
        train_df: Training DataFrame with geohash and demand columns.
        test_df: Test DataFrame with geohash column.

    Returns:
        Tuple of (train_df, test_df) with neighbor_demand_mean column added.
    """
    BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"

    # Use geohash_raw (string) if available, otherwise geohash
    gh_col = "geohash_raw" if "geohash_raw" in train_df.columns else "geohash"

    gh_demand_mean = train_df.groupby(gh_col)["demand"].mean().to_dict()
    global_mean = float(train_df["demand"].mean())

    def get_neighbor_mean(gh: str) -> float:
        if not gh or not isinstance(gh, str) or len(gh) < 2:
            return global_mean
        prefix = gh[:-1]
        last_char = gh[-1].lower()
        if last_char not in BASE32:
            return global_mean
        idx = BASE32.index(last_char)
        approx_neighbors = [
            prefix + BASE32[(idx - 1) % 32],
            prefix + BASE32[(idx + 1) % 32],
        ]
        demands = [gh_demand_mean.get(n, np.nan) for n in approx_neighbors]
        valid = [d for d in demands if not np.isnan(d)]
        return float(np.mean(valid)) if valid else global_mean

    all_geohashes = set(train_df[gh_col].unique()) | set(test_df[gh_col].unique())
    neighbor_map = {gh: get_neighbor_mean(gh) for gh in all_geohashes}

    train_out = train_df.copy()
    test_out = test_df.copy()

    train_out["neighbor_demand_mean"] = train_out[gh_col].map(neighbor_map).fillna(global_mean)
    test_out["neighbor_demand_mean"] = test_out[gh_col].map(neighbor_map).fillna(global_mean)

    logger.info(
        f"add_neighbor_demand_features: added neighbor_demand_mean "
        f"for {len(all_geohashes)} geohashes"
    )
    return train_out, test_out


# ---------------------------------------------------------------------------
# 7. Demand ratio features
# ---------------------------------------------------------------------------

def add_demand_ratio_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add demand ratio features (relative to global/geohash/hour means).

    Ratios generalize better across days than absolute demand values.

    Args:
        train_df: Training DataFrame with geohash, hour, demand columns.
        test_df: Test DataFrame with geohash, hour columns.

    Returns:
        Tuple of (train_df, test_df) with ratio features added.
    """
    train_out = train_df.copy()
    test_out = test_df.copy()

    global_mean = float(train_df["demand"].mean())

    # Use geohash_raw (string) if available, otherwise geohash
    gh_col = "geohash_raw" if "geohash_raw" in train_df.columns else "geohash"

    # Geohash demand ratio
    gh_mean = train_df.groupby(gh_col)["demand"].mean()
    train_out["gh_demand_ratio"] = (
        train_out[gh_col].map(gh_mean).fillna(global_mean) / global_mean
    )
    test_out["gh_demand_ratio"] = (
        test_out[gh_col].map(gh_mean).fillna(global_mean) / global_mean
    )

    # Hour demand ratio
    if "hour" in train_df.columns:
        hr_mean = train_df.groupby("hour")["demand"].mean()
        train_out["hour_demand_ratio"] = (
            train_out["hour"].map(hr_mean).fillna(global_mean) / global_mean
        )
        test_out["hour_demand_ratio"] = (
            test_out["hour"].map(hr_mean).fillna(global_mean) / global_mean
        )

    logger.info("add_demand_ratio_features: added gh_demand_ratio, hour_demand_ratio")
    return train_out, test_out


# ---------------------------------------------------------------------------
# 8. Peak hour features
# ---------------------------------------------------------------------------

def add_peak_hour_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary peak hour flags for traffic patterns.

    Args:
        df: DataFrame with an hour column.

    Returns:
        DataFrame with peak hour binary features added.
    """
    out = df.copy()

    if "hour" not in out.columns:
        out["hour"] = out["timestamp"].apply(
            lambda ts: int(str(ts).strip().split(":")[0])
        )

    out["is_morning_peak"] = ((out["hour"] >= 7) & (out["hour"] <= 10)).astype(int)
    out["is_evening_peak"] = ((out["hour"] >= 17) & (out["hour"] <= 20)).astype(int)
    out["is_night"] = ((out["hour"] >= 22) | (out["hour"] <= 5)).astype(int)
    out["is_midday"] = ((out["hour"] >= 11) & (out["hour"] <= 16)).astype(int)

    logger.info(
        "add_peak_hour_features: added is_morning_peak, is_evening_peak, "
        "is_night, is_midday"
    )
    return out


# ---------------------------------------------------------------------------
# 9. Master feature builder
# ---------------------------------------------------------------------------

def build_advanced_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full advanced feature engineering pipeline.

    Execution order:
      1.   Parse ``hour`` from ``timestamp`` (required by downstream steps).
      2.   (DISABLED) Decode geohash → lat, lon.
      3.   Add geohash prefix features (prefix_4, prefix_5).
      3.5. Add geohash prefix demand statistics (prefix3/4/5 mean/std/count).
      4.   Add neighbor demand features (approximate geohash adjacency).
      5.   Impute missing Temperature values.
      6.   Add aggregate demand statistics.
      7.   Add demand ratio features (geohash and hour ratios vs global mean).
      8.   Add peak hour binary flags.
      8.5. Add interaction features (lag×time, lag_ratio, lanes×peak).
      9.   Apply fold-wise target encoding for all group combinations.

    All statistics and encodings are derived from the training set only;
    test rows receive the full-training-set version to prevent leakage.

    Args:
        train_df: Raw training DataFrame.
        test_df: Raw test DataFrame.
        config: Config dict. Expected keys:
            - ``target`` (str): Name of the target column (e.g. ``'demand'``).
            - ``n_folds`` (int): Number of CV folds for target encoding.
            - ``seed`` (int): Random seed for fold splitting.

    Returns:
        Tuple of (feature-engineered train_df, feature-engineered test_df).
    """
    target_col: str = config.get("target", "demand")
    n_folds: int = int(config.get("n_folds", 5))
    seed: int = int(config.get("seed", 42))

    logger.info(
        f"build_advanced_features: starting pipeline — "
        f"target='{target_col}', n_folds={n_folds}, seed={seed}"
    )

    # Step 1: Extract hour
    logger.info("Step 1/9 — extracting hour from timestamp")
    train_df = _add_hour_column(train_df)
    test_df = _add_hour_column(test_df)

    # Step 2: (DISABLED) Decode geohash → lat, lon
    # Disabled: dataset geohashes are synthetic — decode produces Indonesia
    # coordinates (lat ≈ -2.8°, lon ≈ 101.5°), not Bengaluru. These features
    # are meaningless noise that hurts generalization. Geohash prefix features
    # (Step 3) still provide valid spatial grouping signal.
    logger.info(
        "Step 2/9 — SKIPPED geohash lat/lon decode "
        "(synthetic geohashes decode to Indonesia, not Bengaluru)"
    )

    # Step 3: Geohash prefix features
    logger.info("Step 3/9 — adding geohash prefix features")
    train_df = add_geohash_prefix_features(train_df)
    test_df = add_geohash_prefix_features(test_df)

    # Step 3.5: Geohash prefix demand statistics (prefix3/4/5 mean/std/count)
    logger.info("Step 3.5/9 — adding geohash prefix demand statistics")
    train_df, test_df = add_geohash_prefix_stats(train_df, test_df)

    # Step 4: Neighbor demand features
    logger.info("Step 4/9 — adding neighbor demand features")
    train_df, test_df = add_neighbor_demand_features(train_df, test_df)

    # Step 5: Temperature imputation
    logger.info("Step 5/9 — imputing Temperature")
    train_df, test_df = impute_temperature(train_df, test_df)

    # Step 6: Aggregate statistics
    logger.info("Step 6/9 — adding aggregate demand statistics")
    train_df, test_df = add_aggregate_stats(train_df, test_df)

    # Step 7: Demand ratio features
    logger.info("Step 7/9 — adding demand ratio features")
    train_df, test_df = add_demand_ratio_features(train_df, test_df)

    # Step 8: Peak hour features
    logger.info("Step 8/9 — adding peak hour features")
    train_df = add_peak_hour_features(train_df)
    test_df = add_peak_hour_features(test_df)

    # Step 8.5: Interaction features (lag×time, lag_ratio, lanes×peak)
    logger.info("Step 8.5/9 — adding interaction features")
    train_df, test_df = add_interaction_features(train_df, test_df)

    # Step 9: Fold-wise target encoding
    logger.info("Step 9/9 — applying fold-wise target encoding")
    train_df, test_df = _apply_all_target_encodings(
        train_df, test_df, target_col, n_folds=n_folds, seed=seed
    )

    logger.info(
        f"build_advanced_features: complete — "
        f"train {train_df.shape}, test {test_df.shape}"
    )
    return train_df, test_df
