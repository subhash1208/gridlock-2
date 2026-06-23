"""Pure spatial statistics functions for violation hotspot analysis.

Contains zero I/O operations and zero side effects.  Accepts pre-computed
count arrays and coordinate arrays; returns statistic arrays.

Includes:
- Getis-Ord Gi* with FDR correction (Benjamini-Hochberg)
- Empirical-Bayes (Poisson-Gamma) shrinkage for sparse cells
- Little's Law obstruction scoring
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def getis_ord_gi_star(
    cell_counts: np.ndarray,
    coords_xy: np.ndarray,
    k_neighbors: int = 6,
    permutations: int = 99,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Getis-Ord Gi* local spatial statistic with FDR correction.

    Builds a k-nearest-neighbour spatial weights matrix from ``coords_xy``
    (row-standardised), then runs ``esda.getisord.G_Local`` on
    ``cell_counts``.  Applies Benjamini-Hochberg FDR correction to
    p-values — only cells surviving FDR at α=0.05 are certified hotspots.

    Note: ``coords_xy`` must use (longitude, latitude) order because
    ``libpysal.weights.KNN`` expects Cartesian (x, y) — the caller is
    responsible for passing columns in ``[lon, lat]`` order.

    Args:
        cell_counts: 1-D array of violation counts per spatial unit (n,).
        coords_xy: Array of shape (n, 2) with [x, y] (i.e. [lon, lat])
            coordinates.  libpysal treats the first column as x (east) and
            the second as y (north).
        k_neighbors: Number of nearest neighbours for the spatial weights
            matrix.  Automatically clamped to ``len(coords_xy) - 1`` when
            the dataset is small.
        permutations: Number of random permutations for the simulated
            p-value (``g.p_sim``).

    Returns:
        Tuple of (z_scores, p_values, fdr_significant):
            z_scores (np.ndarray): Getis-Ord Gi* z-scores, shape (n,).
                Higher values indicate spatial clustering of high counts.
            p_values (np.ndarray): Simulated p-values, shape (n,).
            fdr_significant (np.ndarray): Boolean array, shape (n,).
                True only for cells that survive Benjamini-Hochberg FDR
                at α=0.05 AND have z_score > 0 (certified hotspots).
    """
    from esda.getisord import G_Local  # lazy import — esda is optional dep
    from libpysal.weights import KNN

    k = min(k_neighbors, len(coords_xy) - 1)
    w = KNN.from_array(coords_xy, k=k)
    w.transform = "R"  # row-standardise

    g = G_Local(cell_counts, w, transform="R", permutations=permutations)

    # Benjamini-Hochberg FDR correction
    fdr_mask = _benjamini_hochberg_fdr(g.p_sim, alpha=0.05)
    # Only hot (z > 0) cells that survive FDR are certified hotspots
    fdr_significant = fdr_mask & (g.Zs > 0)

    n_fdr = int(fdr_significant.sum())
    n_raw = int(((g.p_sim < 0.05) & (g.Zs > 0)).sum())
    logger.info(
        "Gi*: %d raw significant (p<0.05) → %d FDR-certified hotspots",
        n_raw, n_fdr,
    )

    return g.Zs, g.p_sim, fdr_significant


def _benjamini_hochberg_fdr(
    p_values: np.ndarray, alpha: float = 0.05
) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR correction to an array of p-values.

    Controls the False Discovery Rate at level α.  Multiple testing without
    FDR inflates false positive hotspot claims (e.g. 199 raw significant →
    10 FDR-certified).

    Args:
        p_values: Array of raw p-values.
        alpha: Target FDR level (default 0.05).

    Returns:
        Boolean array where True = survives FDR correction.
    """
    n = len(p_values)
    if n == 0:
        return np.array([], dtype=bool)

    # Sort p-values and find BH threshold
    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]

    # BH critical values: (rank / n) * alpha
    bh_critical = np.arange(1, n + 1) / n * alpha

    # Find largest k where p_(k) <= (k/n) * alpha
    below = sorted_p <= bh_critical
    if not below.any():
        return np.zeros(n, dtype=bool)

    # All p-values with rank <= k_max are significant
    k_max = np.max(np.where(below)[0])

    significant = np.zeros(n, dtype=bool)
    significant[sorted_indices[:k_max + 1]] = True
    return significant


def empirical_bayes_shrinkage(
    counts: np.ndarray,
    exposure: np.ndarray | None = None,
) -> np.ndarray:
    """Apply Poisson-Gamma empirical Bayes shrinkage to cell counts.

    Stabilises rate estimates for sparse cells by shrinking them towards the
    global mean.  Cells with few observations are pulled more strongly
    towards the prior; cells with many observations retain their raw rate.

    Uses method-of-moments to estimate the Gamma prior parameters (α, β)
    from the observed count distribution, then computes posterior means.

    Args:
        counts: 1-D array of observed violation counts per cell.
        exposure: 1-D array of exposure (e.g. days observed per cell).
            If None, all cells assumed to have equal exposure (1.0).

    Returns:
        Shrinkage-adjusted rate estimates, same shape as counts.
        For cells with high counts, values are close to raw rates.
        For sparse cells, values are pulled towards the global mean.
    """
    n = len(counts)
    if n == 0:
        return np.array([], dtype=np.float64)

    if exposure is None:
        exposure = np.ones(n, dtype=np.float64)

    # Observed rates
    rates = counts.astype(np.float64) / np.maximum(exposure, 1e-10)

    # Method-of-moments for Gamma(α, β) prior on rates
    rate_mean = float(np.mean(rates))
    rate_var = float(np.var(rates))

    if rate_var <= 0 or rate_mean <= 0:
        return rates  # No shrinkage possible

    # Gamma prior parameters: mean = α/β, var = α/β²
    # → β = mean/var, α = mean × β
    beta_prior = rate_mean / rate_var
    alpha_prior = rate_mean * beta_prior

    # Posterior mean under Poisson-Gamma model:
    # posterior_mean = (counts + α) / (exposure + β)
    posterior_rates = (counts + alpha_prior) / (exposure + beta_prior)

    logger.info(
        "Empirical Bayes shrinkage: α=%.2f, β=%.2f, mean rate %.4f → %.4f",
        alpha_prior, beta_prior, rate_mean, float(np.mean(posterior_rates)),
    )
    return posterior_rates


def compute_obstruction_score(
    hourly_counts: np.ndarray,
    severity_weights: np.ndarray,
    dwell_minutes: float = 15.0,
    observation_days: int = 1,
) -> np.ndarray:
    """Compute Little's Law obstruction score per cell-hour slot.

    Models the expected number of concurrent obstructing vehicles using
    queueing theory: EN = λ × W, where λ = arrival rate (vehicles/min)
    and W = mean service time (dwell duration in minutes).

    Weighted by severity to produce a traffic-harm metric, not just a
    count metric.  This is physically grounded — it estimates HOW MANY
    vehicles are blocking at any given moment.

    Args:
        hourly_counts: Violation counts per cell-hour slot.
        severity_weights: Mean severity [0, 1] per cell-hour slot.
            Same shape as hourly_counts.
        dwell_minutes: Assumed mean illegal parking duration in minutes.
            Default 15 min (conservative estimate for Bengaluru).
        observation_days: Number of days the counts span.
            Used to convert total counts to per-day arrival rates.

    Returns:
        Obstruction scores per slot.  Higher = more concurrent
        vehicles blocking traffic at that location and time.

    Formula:
        λ = count / (observation_days × 60 min/hour)
        EN = λ × dwell_minutes
        obstruction = EN × mean_severity
    """
    # Arrival rate: vehicles per minute during that hour
    lambda_per_min = hourly_counts.astype(np.float64) / (
        max(observation_days, 1) * 60.0
    )

    # Expected concurrent obstructers (Little's Law)
    en_concurrent = lambda_per_min * dwell_minutes

    # Severity-weighted obstruction
    obstruction = en_concurrent * severity_weights

    return obstruction
