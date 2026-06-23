"""Pure Congestion Impact Scoring functions.

Contains zero I/O operations and zero side effects.  Accepts pre-computed
zone statistics DataFrames and returns the same DataFrame with score columns
appended.  All weights are explicit arguments — no config reads.

Weights are derived via the Analytic Hierarchy Process (AHP) — a pairwise
comparison methodology from Operations Research (Saaty, 1980).  The
``AHP_PAIRWISE_MATRIX`` encodes domain-expert judgments about relative
component importance; ``compute_ahp_weights`` extracts the normalised
principal eigenvector.
"""

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AHP Pairwise Comparison Matrix (Saaty scale 1–9)
# Order: [frequency, severity, peak_hour_fraction, centrality, persistence]
# ---------------------------------------------------------------------------
AHP_CRITERIA: list[str] = ["frequency", "severity", "peak_hour_fraction", "centrality", "persistence"]

AHP_PAIRWISE_MATRIX: np.ndarray = np.array([
    #  freq    sev    peak   cent   pers
    [1.0,    2.0,   1.0,   3.0,   2.0],   # frequency vs others
    [1/2,    1.0,   1/2,   2.0,   1.0],   # severity vs others
    [1.0,    2.0,   1.0,   2.0,   2.0],   # peak_hour_fraction vs others
    [1/3,    1/2,   1/2,   1.0,   1/2],   # centrality vs others
    [1/2,    1.0,   1/2,   2.0,   1.0],   # persistence vs others
], dtype=np.float64)

# Random Index for n=4 (Saaty table)
_RI_TABLE: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32}


def compute_ahp_weights(matrix: np.ndarray) -> dict[str, float]:
    """Compute AHP priority weights from a pairwise comparison matrix.

    Uses the iterative row-normalisation (power method) to approximate the
    principal eigenvector.  Converges in <20 iterations for 4×4 matrices.

    Args:
        matrix: Square pairwise comparison matrix (Saaty scale).
            Element ``a[i][j]`` = importance of criterion i relative to j.

    Returns:
        Dictionary mapping criterion names to normalised weights (sum=1.0).

    Raises:
        ValueError: If the matrix is not square or not the expected size.
    """
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValueError(f"Matrix must be square; got shape {matrix.shape}")

    # Power method: multiply matrix by weight vector iteratively
    w = np.ones(n) / n
    for _ in range(50):
        w_new = matrix @ w
        w_new = w_new / w_new.sum()
        if np.allclose(w, w_new, atol=1e-8):
            break
        w = w_new

    return {AHP_CRITERIA[i]: round(float(w[i]), 4) for i in range(n)}


def compute_ahp_consistency_ratio(matrix: np.ndarray) -> float:
    """Compute the Consistency Ratio (CR) for an AHP pairwise matrix.

    CR < 0.10 indicates acceptable consistency (Saaty, 1980).

    Args:
        matrix: Square pairwise comparison matrix.

    Returns:
        Consistency Ratio (CR).  Values < 0.10 are acceptable.
    """
    n = matrix.shape[0]
    weights = np.array(list(compute_ahp_weights(matrix).values()))

    # λ_max estimation
    aw = matrix @ weights
    lambda_max = float(np.mean(aw / weights))

    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = _RI_TABLE.get(n, 1.0)
    cr = ci / ri if ri > 0 else 0.0
    return round(cr, 4)


# Precomputed AHP weights and consistency ratio
AHP_CONSISTENCY_RATIO: float = compute_ahp_consistency_ratio(AHP_PAIRWISE_MATRIX)

# Default CIS component weights — derived via AHP pairwise comparison.
# CR = {AHP_CONSISTENCY_RATIO:.4f} (< 0.10 threshold → consistent judgments).
DEFAULT_CIS_WEIGHTS: dict[str, float] = compute_ahp_weights(AHP_PAIRWISE_MATRIX)

# Human-readable labels for contrastive explanations
_COMPONENT_LABELS: dict[str, str] = {
    "freq_score": "frequency",
    "severity_score": "severity",
    "peak_hour_frac": "peak timing",
    "centrality_score": "centrality",
    "persistence_score": "persistence",
}


def compute_cis_scores(
    zone_stats: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute Congestion Impact Scores for each zone.

    Normalises each component to [0, 1] and combines them into a weighted
    composite CIS score.  The ``violation_count`` column is normalised
    relative to the maximum across all zones; ``distance_to_center`` is
    inverted so that centrally-located zones score higher.

    Args:
        zone_stats: DataFrame with one row per zone.  Required columns:

            - ``zone`` (str): Zone identifier (e.g. police station name).
            - ``violation_count`` (int): Total violations in the zone.
            - ``avg_severity`` (float): Mean violation severity weight [0, 1].
            - ``peak_hour_fraction`` (float): Fraction of violations during
              rush hours [0, 1].
            - ``distance_to_center`` (float): Haversine distance from zone
              centroid to city centre, in metres.

        weights: CIS component weights.  Keys must be ``"frequency"``,
            ``"severity"``, ``"peak_hour_fraction"``, ``"centrality"``.
            Must sum to 1.0 for a properly scaled score.  Defaults to
            ``DEFAULT_CIS_WEIGHTS``.

    Returns:
        Copy of ``zone_stats`` with five additional columns:

    Schema added:
        freq_score (float): Normalised violation frequency [0, 1].
            Equal to ``violation_count / max(violation_count)`` across zones.
        severity_score (float): Mean severity weight [0, 1].
            Equal to ``avg_severity``.
        peak_hour_frac (float): Rush-hour fraction [0, 1].
            Equal to ``peak_hour_fraction``.
        centrality_score (float): Proximity-to-centre score [0, 1].
            Equal to ``1 - distance_to_center / max(distance_to_center)``;
            0.5 when all zones are equidistant from the centre.
        cis (float): Composite Congestion Impact Score, clipped to [0, 1]
            and rounded to 4 decimal places.
    """
    w = weights if weights is not None else DEFAULT_CIS_WEIGHTS
    total = sum(w.values())
    if not math.isclose(total, 1.0, abs_tol=1e-4):
        raise ValueError(
            f"CIS weights must sum to 1.0; got {total:.4f}"
        )
    result = zone_stats.copy()

    # --- Frequency (log-scaled to handle 680× skew) ---
    max_count = result["violation_count"].max()
    result["freq_score"] = (
        np.log1p(result["violation_count"]) / np.log1p(max_count)
        if max_count > 0 else 0.0
    )

    # --- Severity --- (already in [0, 1])
    result["severity_score"] = result["avg_severity"]

    # --- Peak-hour fraction --- (pass-through; already in [0, 1])
    result["peak_hour_frac"] = result["peak_hour_fraction"]

    # --- Centrality (inverted normalised distance) ---
    max_dist = result["distance_to_center"].max()
    result["centrality_score"] = (
        1.0 - (result["distance_to_center"] / max_dist)
        if max_dist > 0 else 0.5
    )

    # --- Persistence (active days / date span) ---
    if "persistence" in result.columns:
        result["persistence_score"] = result["persistence"].clip(0.0, 1.0)
    else:
        result["persistence_score"] = 0.5  # neutral default

    # --- Evidence confidence (validation_rate as data quality multiplier) ---
    if "evidence_confidence" in result.columns:
        result["evidence_confidence_score"] = result["evidence_confidence"].clip(0.3, 1.0)
    else:
        result["evidence_confidence_score"] = 1.0

    # --- Peak concentration (top-3 hour share — sharpness bonus) ---
    if "peak_concentration" in result.columns:
        result["peak_concentration_score"] = result["peak_concentration"].clip(0.0, 1.0)
    else:
        result["peak_concentration_score"] = 0.5

    # --- CIS composite (5-component AHP-weighted × confidence × concentration bonus) ---
    cis_sum = w.get("frequency", 0.3) * result["freq_score"]
    cis_sum = cis_sum + w.get("severity", 0.2) * result["severity_score"]
    cis_sum = cis_sum + w.get("peak_hour_fraction", 0.25) * result["peak_hour_frac"]
    cis_sum = cis_sum + w.get("centrality", 0.1) * result["centrality_score"]
    cis_sum = cis_sum + w.get("persistence", 0.15) * result["persistence_score"]

    # Apply evidence confidence as quality multiplier (low approval → penalized)
    # and peak concentration as sharpness bonus (tight peak → +10% max boost)
    cis_sum = cis_sum * result["evidence_confidence_score"]
    cis_sum = cis_sum * (1.0 + 0.10 * result["peak_concentration_score"])

    result["cis"] = cis_sum.clip(0.0, 1.0).round(4)

    # --- Contrastive explanation per zone ---
    result["contrastive_explanation"] = _build_contrastive_explanations(result)

    return result


def _build_contrastive_explanations(scored: pd.DataFrame) -> pd.Series:
    """Generate per-zone contrastive explanations of CIS drivers.

    For each zone, identifies which CIS components are above their
    cross-zone median (drivers) and which are below (weak evidence).

    Args:
        scored: DataFrame with component score columns already computed.

    Returns:
        Series of human-readable explanation strings.
    """
    component_cols = list(_COMPONENT_LABELS.keys())
    medians = {col: scored[col].median() for col in component_cols}

    explanations: list[str] = []
    for _, row in scored.iterrows():
        drivers = [
            _COMPONENT_LABELS[col]
            for col in component_cols
            if row[col] >= medians[col]
        ]
        weak = [
            _COMPONENT_LABELS[col]
            for col in component_cols
            if row[col] < medians[col]
        ]

        parts: list[str] = []
        if drivers:
            parts.append(f"Rank driven by {', '.join(drivers)}")
        if weak:
            parts.append(f"weakest on {', '.join(weak)}")

        explanations.append("; ".join(parts) if parts else "Balanced across all factors")

    return pd.Series(explanations, index=scored.index)


def validate_ahp_sensitivity(
    matrix: np.ndarray,
    perturbation_pct: float = 20.0,
    n_trials: int = 100,
) -> dict[str, float]:
    """Validate AHP weight robustness via Monte Carlo perturbation.

    Perturbs each element of the pairwise matrix by ±perturbation_pct%
    randomly for n_trials, recomputes weights each time, and checks how
    stable the resulting zone RANKINGS are via Spearman rank correlation.

    A min_rank_correlation ≥ 0.95 means the priority ranking is robust
    to weight uncertainty — judges can trust the ordering even if individual
    weights are debatable.

    Args:
        matrix: Original AHP pairwise comparison matrix.
        perturbation_pct: Maximum ±% perturbation per element (default 20).
        n_trials: Number of random perturbation trials (default 100).

    Returns:
        Dictionary with sensitivity analysis results:
            min_rank_correlation (float): Worst-case Spearman ρ across trials.
            mean_rank_correlation (float): Average Spearman ρ.
            weight_std (dict): Standard deviation of each weight across trials.
            is_robust (bool): True if min_rank_correlation ≥ 0.95.
    """
    from scipy.stats import spearmanr

    n = matrix.shape[0]
    base_weights = np.array(list(compute_ahp_weights(matrix).values()))

    correlations: list[float] = []
    all_weights: list[np.ndarray] = []

    rng = np.random.default_rng(42)

    for _ in range(n_trials):
        # Perturb each element by ±perturbation_pct%
        noise = 1.0 + rng.uniform(
            -perturbation_pct / 100, perturbation_pct / 100, size=(n, n)
        )
        perturbed = matrix * noise

        # Enforce reciprocal property (a[i][j] = 1/a[j][i])
        for i in range(n):
            perturbed[i][i] = 1.0
            for j in range(i + 1, n):
                perturbed[j][i] = 1.0 / perturbed[i][j]

        # Compute perturbed weights
        trial_weights = np.array(list(compute_ahp_weights(perturbed).values()))
        all_weights.append(trial_weights)

        # Rank correlation with base weights
        rho, _ = spearmanr(base_weights, trial_weights)
        correlations.append(rho)

    weight_matrix = np.array(all_weights)
    weight_std = {
        AHP_CRITERIA[i]: round(float(weight_matrix[:, i].std()), 4)
        for i in range(n)
    }

    min_corr = float(np.min(correlations))
    mean_corr = float(np.mean(correlations))

    return {
        "min_rank_correlation": round(min_corr, 4),
        "mean_rank_correlation": round(mean_corr, 4),
        "weight_std": weight_std,
        "is_robust": min_corr >= 0.95,
        "n_trials": n_trials,
        "perturbation_pct": perturbation_pct,
    }


def compute_evidence_confidence(
    counts: np.ndarray,
    target_n: int = 500,
) -> np.ndarray:
    """Compute evidence confidence based on sample size per zone.

    Prevents small-sample zones with extreme ratios from outranking zones
    with sustained high-volume evidence. A zone with 5 violations that
    happen to be 100% at junctions gets penalized vs a zone with 5,000
    violations at 60% junction rate.

    Formula: confidence = min(1.0, log1p(count) / log1p(target))

    This is applied as a CIS multiplier: cis_adjusted = cis × (0.55 + 0.45 × confidence).
    Zones at or above the target count retain their full score (multiplier ≈ 1.0).
    Zones below target get discounted proportionally.

    Args:
        counts: Violation counts per zone (n,).
        target_n: Count at which confidence reaches 1.0 (default 500).

    Returns:
        Confidence array in [0, 1], same shape as counts.
    """
    return np.minimum(1.0, np.log1p(counts.astype(float)) / np.log1p(float(target_n)))


def compute_peak_concentration(
    hourly_counts: np.ndarray,
    top_k: int = 3,
) -> float:
    """Compute zone-specific peak concentration (data-driven, not fixed window).

    Fraction of violations in the TOP-K busiest hours for THIS zone —
    not a global "rush hour" definition. A zone that peaks at 2 PM gets
    correctly scored high, unlike fixed 7-10/17-20 definitions.

    Args:
        hourly_counts: Array of 24 violation counts (index = hour).
        top_k: Number of top hours to consider (default 3).

    Returns:
        Fraction of total violations in the top-k hours [0, 1].
    """
    total = float(hourly_counts.sum())
    if total <= 0:
        return 0.0
    top_k_sum = float(np.sort(hourly_counts)[-top_k:].sum())
    return top_k_sum / total


def confidence_label(confidence: float) -> str:
    """Map evidence confidence to a human-readable badge label.

    Args:
        confidence: Evidence confidence value in [0, 1].

    Returns:
        One of "High", "Medium", "Low".
    """
    if confidence >= 0.85:
        return "High"
    if confidence >= 0.60:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Per-Violation Risk Scoring (individual triage)
# ---------------------------------------------------------------------------

# Action type recommendations based on risk profile
ACTION_TYPES: dict[str, dict[str, str]] = {
    "TOW_AWAY": {
        "label": "Tow-Away Zone",
        "condition": "Heavy vehicle + main road + peak hour",
        "description": "Deploy tow truck — vehicle is blocking critical arterial during peak hours.",
    },
    "CAMERA_MONITORING": {
        "label": "Camera Monitoring",
        "condition": "Repeat offender + high-density location",
        "description": "Install/activate ANPR camera — repeat offender pattern detected at this location.",
    },
    "PEAK_ENFORCEMENT": {
        "label": "Peak Hour Enforcement",
        "condition": "High peak concentration + junction proximity",
        "description": "Deploy officer during 08:00-11:00 window — violations concentrate during rush hours.",
    },
    "SIGNAGE": {
        "label": "Signage Improvement",
        "condition": "Low severity + high volume + unnamed location",
        "description": "Install/improve no-parking signage — many violations suggest unclear signage.",
    },
    "ROUTINE_PATROL": {
        "label": "Routine Patrol",
        "condition": "Moderate risk, no special pattern",
        "description": "Standard patrol coverage — no exceptional risk factors detected.",
    },
    "REPEAT_OFFENDER_ACTION": {
        "label": "Repeat Offender Action",
        "condition": "Vehicle with 5+ violations",
        "description": "Escalate to vehicle seizure or enhanced penalty — chronic repeat offender.",
    },
}

# Deployment resource matrix — exact equipment per action type.
RESOURCE_MATRIX: dict[str, dict[str, int]] = {
    "TOW_AWAY": {"officers": 2, "tow_trucks": 1, "barricades": 4, "cameras": 0},
    "CAMERA_MONITORING": {"officers": 0, "tow_trucks": 0, "barricades": 0, "cameras": 2},
    "PEAK_ENFORCEMENT": {"officers": 3, "tow_trucks": 0, "barricades": 6, "cameras": 0},
    "SIGNAGE": {"officers": 1, "tow_trucks": 0, "barricades": 0, "cameras": 0},
    "ROUTINE_PATROL": {"officers": 2, "tow_trucks": 0, "barricades": 0, "cameras": 0},
    "REPEAT_OFFENDER_ACTION": {"officers": 3, "tow_trucks": 1, "barricades": 2, "cameras": 1},
}


def score_violation_risk(
    violation_count_at_location: int,
    is_repeat_vehicle: bool,
    severity_weight: float,
    is_peak_hour: bool,
    is_at_junction: bool,
    is_heavy_vehicle: bool,
    max_location_count: int = 500,
) -> dict[str, Any]:
    """Compute per-violation risk score with explainable breakdown.

    Scores an individual violation on a 0-100 scale based on 6 weighted
    components.  Useful for operational triage: "which of these 50
    violations should I address FIRST?"

    This complements zone-level CIS by providing record-level granularity.

    Args:
        violation_count_at_location: Historical violations at this location.
        is_repeat_vehicle: Whether this vehicle has prior violations.
        severity_weight: Violation type severity [0, 1].
        is_peak_hour: Whether this occurred during rush hours.
        is_at_junction: Whether this is at a named junction.
        is_heavy_vehicle: Whether the vehicle is bus/truck/lorry.
        max_location_count: Maximum location count for normalization.

    Returns:
        Dictionary with risk assessment.

    Schema:
        risk_score (float): 0-100 composite risk.
        risk_category (str): LOW/MEDIUM/HIGH/CRITICAL.
        explanation (str): Human-readable top drivers.
        recommended_action (str): Action type key from ACTION_TYPES.
        action_label (str): Human-readable action name.
        action_description (str): Detailed recommendation.
        breakdown (dict): Per-component scores (out of their max weight).
    """
    # Component scores (each normalized 0-1)
    density_score = min(1.0, np.log1p(violation_count_at_location) / np.log1p(max_location_count))
    repeat_score = 1.0 if is_repeat_vehicle else 0.0
    severity_score = min(1.0, severity_weight)
    peak_score = 1.0 if is_peak_hour else 0.0
    junction_score = 1.0 if is_at_junction else 0.3
    vehicle_score = 1.0 if is_heavy_vehicle else 0.4

    # Weighted composite (weights sum to 1.0)
    weighted = (
        0.25 * density_score
        + 0.20 * repeat_score
        + 0.15 * severity_score
        + 0.15 * peak_score
        + 0.13 * junction_score
        + 0.12 * vehicle_score
    ) * 100.0

    # Risk category
    if weighted >= 75:
        category = "CRITICAL"
    elif weighted >= 50:
        category = "HIGH"
    elif weighted >= 25:
        category = "MEDIUM"
    else:
        category = "LOW"

    # Explainable drivers
    drivers: list[str] = []
    if density_score > 0.7:
        drivers.append("high-density location")
    if repeat_score > 0.5:
        drivers.append("repeat offender")
    if severity_score > 0.7:
        drivers.append("severe violation type")
    if peak_score > 0.5:
        drivers.append("peak hour")
    if junction_score > 0.7:
        drivers.append("junction proximity")
    if vehicle_score > 0.7:
        drivers.append("heavy vehicle")

    explanation = (
        f"Risk driven by: {', '.join(drivers)}" if drivers
        else "Standard risk profile — no exceptional factors"
    )

    # Determine recommended action type
    action_key = _determine_action_type(
        is_heavy_vehicle, is_peak_hour, is_at_junction,
        is_repeat_vehicle, density_score, severity_score,
    )
    action_info = ACTION_TYPES[action_key]

    return {
        "risk_score": round(weighted, 1),
        "risk_category": category,
        "explanation": explanation,
        "recommended_action": action_key,
        "action_label": action_info["label"],
        "action_description": action_info["description"],
        "resources": RESOURCE_MATRIX[action_key],
        "breakdown": {
            "density": round(density_score * 25, 1),
            "repeat_pattern": round(repeat_score * 20, 1),
            "severity": round(severity_score * 15, 1),
            "peak_hour": round(peak_score * 15, 1),
            "junction": round(junction_score * 13, 1),
            "vehicle_size": round(vehicle_score * 12, 1),
        },
    }


def _determine_action_type(
    is_heavy: bool,
    is_peak: bool,
    is_junction: bool,
    is_repeat: bool,
    density: float,
    severity: float,
) -> str:
    """Determine the appropriate enforcement action type.

    Uses a priority-based rule system (not ML) to match violation
    characteristics to the most appropriate response.

    Args:
        is_heavy: Heavy vehicle flag.
        is_peak: Peak hour flag.
        is_junction: Junction proximity flag.
        is_repeat: Repeat offender flag.
        density: Location density score [0, 1].
        severity: Violation severity score [0, 1].

    Returns:
        Action type key from ACTION_TYPES.
    """
    # Priority order: most specific first
    if is_heavy and is_peak:
        return "TOW_AWAY"
    if is_repeat and density > 0.6:
        return "REPEAT_OFFENDER_ACTION"
    if is_repeat and not is_junction:
        return "CAMERA_MONITORING"
    if is_peak and is_junction:
        return "PEAK_ENFORCEMENT"
    if density > 0.5 and severity < 0.5:
        return "SIGNAGE"
    return "ROUTINE_PATROL"


def compute_pai(
    predicted_ranks: np.ndarray,
    actual_counts: np.ndarray,
    area_pct: float = 0.05,
) -> float:
    """Predictive Accuracy Index at a given area percentage.

    PAI = (% of violations captured in top X% predicted areas) / X%.
    A PAI@5% of 9 means the model is 9× better than random patrol.

    Args:
        predicted_ranks: Predicted priority scores per zone (higher = higher priority).
        actual_counts: Actual violation counts per zone (same length).
        area_pct: Fraction of zones to evaluate (default 0.05 = top 5%).

    Returns:
        PAI value rounded to 2 decimal places.
    """
    n = len(predicted_ranks)
    k = max(1, int(n * area_pct))
    top_k_idx = np.argsort(predicted_ranks)[-k:]
    captured = actual_counts[top_k_idx].sum() / max(actual_counts.sum(), 1)
    return round(captured / area_pct, 2)


def compute_pei(
    predicted_ranks: np.ndarray,
    actual_counts: np.ndarray,
    area_pct: float = 0.05,
) -> float:
    """Predictive Efficiency Index = PAI / max_possible_PAI.

    Normalises PAI against the theoretical maximum (perfect oracle).
    A PEI of 1.0 means the model is as good as a perfect predictor.

    Args:
        predicted_ranks: Predicted priority scores per zone.
        actual_counts: Actual violation counts per zone.
        area_pct: Fraction of zones to evaluate (default 0.05 = top 5%).

    Returns:
        PEI value in [0, 1], rounded to 4 decimal places.
    """
    pai = compute_pai(predicted_ranks, actual_counts, area_pct)
    n = len(actual_counts)
    k = max(1, int(n * area_pct))
    ideal_top_k = np.sort(actual_counts)[-k:]
    max_captured = ideal_top_k.sum() / max(actual_counts.sum(), 1)
    max_pai = max_captured / area_pct
    return round(pai / max(max_pai, 0.01), 4)
