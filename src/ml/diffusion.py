"""Graph-diffusion congestion forecaster — learned spatial spillover model.

Models how parking congestion propagates between zones over time using a
graph-Laplacian diffusion operator with LEARNED parameters:

    x(h+1) = alpha * x(h) + beta * (W - I) @ x(h)

Where:
- x(h) is the per-zone congestion intensity at hour h
- W is a row-normalised distance-decay adjacency matrix
- alpha = persistence/decay (how much stays in place)
- beta = diffusion rate (how much spills to neighbours)
- sigma = spatial decay distance (learned by grid search)

Parameters are fit by OLS from real hour-to-hour dynamics, then validated
on held-out hours. This is strictly better than assumed inverse-distance
weighting because it LEARNS the actual spillover dynamics from data.

References:
    Lighthill-Whitham-Richards (spatial propagation)
    Graph signal processing (Shuman et al., 2013)
"""

import logging
from typing import Any

import numpy as np

from src.core.types import DiffusionForecast

logger = logging.getLogger(__name__)

# Grid search parameters
_SIGMA_GRID_M: tuple[float, ...] = (150.0, 250.0, 400.0, 600.0, 900.0, 1400.0)
_K_NEIGHBORS: int = 6
_TEST_HOURS: tuple[int, ...] = (2, 7, 11, 15, 19, 22)
_EARTH_M: float = 6_371_000.0

# Module-level cache for the last trained W matrix (for displacement predictions)
_last_W: "np.ndarray | None" = None


def build_adjacency_matrix(
    lats: np.ndarray,
    lons: np.ndarray,
    k: int = _K_NEIGHBORS,
    sigma_m: float = 400.0,
) -> np.ndarray:
    """Build row-normalised distance-decay adjacency over k nearest neighbours.

    Args:
        lats: Latitude array (n,).
        lons: Longitude array (n,).
        k: Number of nearest neighbours per node.
        sigma_m: Distance decay scale in metres.

    Returns:
        Row-normalised adjacency matrix W of shape (n, n).
    """
    from sklearn.neighbors import BallTree

    n = len(lats)
    coords_rad = np.radians(np.column_stack([lats, lons]))
    tree = BallTree(coords_rad, metric="haversine")

    kk = min(k + 1, n)
    dist_rad, idx = tree.query(coords_rad, k=kk)
    dist_m = dist_rad * _EARTH_M

    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j_pos in range(kk):
            j = idx[i, j_pos]
            if j == i:
                continue
            W[i, j] = np.exp(-dist_m[i, j_pos] / sigma_m)

    # Row-normalise
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return W / row_sums


def diffuse_step(
    x: np.ndarray,
    W: np.ndarray,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Apply one diffusion step: x(h+1) = alpha*x + beta*(W-I)@x.

    Args:
        x: Current state vector (n,).
        W: Row-normalised adjacency matrix (n, n).
        alpha: Persistence coefficient.
        beta: Diffusion coefficient.

    Returns:
        Next state vector (n,).
    """
    return alpha * x + beta * (W @ x - x)


def fit_diffusion_parameters(
    X: np.ndarray,
    W: np.ndarray,
    train_hours: list[int],
) -> tuple[float, float]:
    """Fit alpha and beta via closed-form OLS on hour transitions.

    Minimizes ||x(h+1) - (alpha*x(h) + beta*(W-I)@x(h))||² over train_hours.

    Args:
        X: Intensity matrix (n_zones, 24) — per-zone hourly congestion.
        W: Adjacency matrix (n_zones, n_zones).
        train_hours: Hours to use for fitting (transitions h → h+1).

    Returns:
        Tuple (alpha, beta) — learned diffusion parameters.
    """
    P_rows: list[np.ndarray] = []
    Y_rows: list[np.ndarray] = []

    for h in train_hours:
        xh = X[:, h]
        P_rows.append(np.column_stack([xh, W @ xh - xh]))
        Y_rows.append(X[:, (h + 1) % 24])

    P = np.vstack(P_rows)
    Y = np.concatenate(Y_rows)

    coef, *_ = np.linalg.lstsq(P, Y, rcond=None)
    return float(coef[0]), float(coef[1])


def train_diffusion_model(
    zone_lats: np.ndarray,
    zone_lons: np.ndarray,
    hourly_intensity: np.ndarray,
) -> DiffusionForecast:
    """Train the graph-diffusion model with grid search over sigma.

    Performs held-out validation on a spread of hours and reports skill
    vs persistence baseline.

    Args:
        zone_lats: Zone centroid latitudes (n,).
        zone_lons: Zone centroid longitudes (n,).
        hourly_intensity: Per-zone hourly intensity matrix (n, 24).
            Each cell = sum of congestion scores for that zone at that hour.

    Returns:
        DiffusionForecast with trained model parameters and diagnostics.
        Note: The learned W matrix is returned separately via the module-level
        _last_W attribute for use by displacement predictions.
    """
    global _last_W
    X = hourly_intensity
    n = X.shape[0]

    if n < 3 or X.max() == 0:
        _last_W = np.eye(n)
        return DiffusionForecast(
            alpha=1.0, beta=0.0, sigma_m=400.0,
            skill_pct=0.0, skill_pct_test=0.0,
            direction_accuracy_pct=0.0,
        )

    all_hours = list(range(24))
    train_hours = [h for h in all_hours if h not in _TEST_HOURS]
    test_hours = list(_TEST_HOURS)

    best: dict[str, Any] | None = None

    for sigma in _SIGMA_GRID_M:
        W = build_adjacency_matrix(zone_lats, zone_lons, _K_NEIGHBORS, sigma)
        a, b = fit_diffusion_parameters(X, W, train_hours)
        rmse_test = _compute_rmse(X, W, a, b, test_hours)
        rmse_base = _compute_rmse_baseline(X, test_hours)

        if best is None or rmse_test < best["rmse_test"]:
            best = {
                "sigma": sigma, "alpha": a, "beta": b, "W": W,
                "rmse_test": rmse_test, "rmse_base": rmse_base,
            }

    # Refit on all hours at best sigma
    W = best["W"]
    alpha, beta = fit_diffusion_parameters(X, W, all_hours)

    # Full metrics
    rmse_all = _compute_rmse(X, W, alpha, beta, all_hours)
    rmse_base_all = _compute_rmse_baseline(X, all_hours)
    skill = (1 - rmse_all / rmse_base_all) * 100 if rmse_base_all > 0 else 0.0
    skill_test = (1 - best["rmse_test"] / best["rmse_base"]) * 100 if best["rmse_base"] > 0 else 0.0
    dir_acc = _directional_accuracy(X, W, alpha, beta, all_hours)

    logger.info(
        "Diffusion model trained: sigma=%.0fm, alpha=%.3f, beta=%.3f, "
        "skill=%.1f%%, direction_acc=%.1f%%",
        best["sigma"], alpha, beta, skill, dir_acc,
    )

    # Store W for callers that need the matrix (e.g. displacement predictions)
    _last_W = W

    return DiffusionForecast(
        alpha=round(alpha, 4),
        beta=round(beta, 4),
        sigma_m=best["sigma"],
        skill_pct=round(skill, 1),
        skill_pct_test=round(skill_test, 1),
        direction_accuracy_pct=round(dir_acc, 1),
    )


def compute_coverage_curve(
    zone_impacts: np.ndarray,
    zone_lats: np.ndarray,
    zone_lons: np.ndarray,
    max_units: int = 20,
    cover_radius_m: float = 1500.0,
) -> dict[str, Any]:
    """Compute diminishing-returns coverage curve for patrol fleet sizing.

    Uses greedy submodular max-coverage: each additional patrol unit covers
    all hotspots within cover_radius_m, maximizing total impact covered.
    The curve shows how much MORE congestion is addressed per additional
    officer — the elbow indicates optimal fleet size.

    Args:
        zone_impacts: Impact score per zone (n,). Higher = more congestion.
        zone_lats: Zone centroid latitudes (n,).
        zone_lons: Zone centroid longitudes (n,).
        max_units: Maximum patrol units to evaluate.
        cover_radius_m: Coverage radius per patrol unit in metres.

    Returns:
        Dictionary with coverage analysis.

    Schema:
        curve (list[float]): Cumulative impact covered at each K (1..max_units).
        marginal (list[float]): Marginal gain of each additional unit.
        recommended_k (int): Elbow point (where marginal < 1% of total).
        total_impact (float): Sum of all zone impacts.
        coverage_at_recommended (float): % of total covered at elbow.
        chosen_zones (list[int]): Indices of chosen patrol stations in order.
    """
    from sklearn.neighbors import BallTree

    n = len(zone_impacts)
    impacts = np.asarray(zone_impacts, dtype=np.float64)
    total = float(impacts.sum())

    if n == 0 or total <= 0:
        return {
            "curve": [], "marginal": [], "recommended_k": 0,
            "total_impact": 0.0, "coverage_at_recommended": 0.0,
            "chosen_zones": [],
        }

    # Build spatial index for coverage queries
    coords_rad = np.radians(np.column_stack([zone_lats, zone_lons]))
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = cover_radius_m / _EARTH_M
    neighbours = tree.query_radius(coords_rad, r=radius_rad)

    # Greedy max-coverage
    covered = np.zeros(n, dtype=bool)
    chosen: list[int] = []
    curve: list[float] = []

    for _ in range(min(max_units, n)):
        best_idx, best_gain = -1, -1.0
        for i in range(n):
            if i in chosen:
                continue
            new_covered = neighbours[i][~covered[neighbours[i]]]
            gain = float(impacts[new_covered].sum())
            if gain > best_gain:
                best_idx, best_gain = i, gain

        if best_idx < 0 or best_gain <= 0:
            break

        chosen.append(best_idx)
        covered[neighbours[best_idx]] = True
        curve.append(float(impacts[covered].sum()))

    # Marginal gains
    marginal = [curve[0]] if curve else []
    for i in range(1, len(curve)):
        marginal.append(curve[i] - curve[i - 1])

    # Elbow: where marginal drops below 1% of total
    recommended_k = len(curve)
    for i, m in enumerate(marginal):
        if m / total < 0.01:
            recommended_k = i
            break

    coverage_at_rec = curve[recommended_k - 1] / total * 100 if recommended_k > 0 and curve else 0.0

    logger.info(
        "Coverage curve: %d units → %.1f%% coverage. Recommended K=%d (%.1f%%)",
        len(curve), curve[-1] / total * 100 if curve else 0,
        recommended_k, coverage_at_rec,
    )

    return {
        "curve": [round(c, 1) for c in curve],
        "marginal": [round(m, 1) for m in marginal],
        "recommended_k": recommended_k,
        "total_impact": round(total, 1),
        "coverage_at_recommended": round(coverage_at_rec, 1),
        "chosen_zones": chosen,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_rmse(
    X: np.ndarray, W: np.ndarray, alpha: float, beta: float, hours: list[int]
) -> float:
    """RMSE of the diffusion model over given hour transitions."""
    se, n = 0.0, 0
    for h in hours:
        pred = diffuse_step(X[:, h], W, alpha, beta)
        actual = X[:, (h + 1) % 24]
        se += float(np.sum((pred - actual) ** 2))
        n += len(actual)
    return (se / max(n, 1)) ** 0.5


def _compute_rmse_baseline(X: np.ndarray, hours: list[int]) -> float:
    """RMSE of persistence baseline (predict no change)."""
    se, n = 0.0, 0
    for h in hours:
        xh = X[:, h]
        actual = X[:, (h + 1) % 24]
        se += float(np.sum((xh - actual) ** 2))
        n += len(actual)
    return (se / max(n, 1)) ** 0.5


def _directional_accuracy(
    X: np.ndarray, W: np.ndarray, alpha: float, beta: float,
    hours: list[int], move_frac: float = 0.05,
) -> float:
    """% of material changes where model predicts correct direction."""
    gmax = float(X.max()) or 1.0
    threshold = move_frac * gmax
    hits, movers = 0, 0

    for h in hours:
        xh = X[:, h]
        actual = X[:, (h + 1) % 24]
        pred = diffuse_step(xh, W, alpha, beta)

        d_actual = actual - xh
        d_pred = pred - xh
        material = np.abs(d_actual) > threshold

        movers += int(material.sum())
        hits += int(np.sum(np.sign(d_pred[material]) == np.sign(d_actual[material])))

    return (hits / max(movers, 1)) * 100
