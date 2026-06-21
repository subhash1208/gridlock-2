"""Pure spatial statistics functions for violation hotspot analysis.

Contains zero I/O operations and zero side effects.  Accepts pre-computed
count arrays and coordinate arrays; returns statistic arrays.
"""

import numpy as np


def getis_ord_gi_star(
    cell_counts: np.ndarray,
    coords_xy: np.ndarray,
    k_neighbors: int = 6,
    permutations: int = 99,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Getis-Ord Gi* local spatial statistic.

    Builds a k-nearest-neighbour spatial weights matrix from ``coords_xy``
    (row-standardised), then runs ``esda.getisord.G_Local`` on
    ``cell_counts``.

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
        Tuple of (z_scores, p_values):
            z_scores (np.ndarray): Getis-Ord Gi* z-scores, shape (n,).
                Higher values indicate spatial clustering of high counts.
            p_values (np.ndarray): Simulated p-values, shape (n,).
                Values below 0.05 indicate statistically significant
                hotspots (when z_score > 0) or coldspots (when z_score < 0).
    """
    from esda.getisord import G_Local  # lazy import — esda is optional dep
    from libpysal.weights import KNN

    k = min(k_neighbors, len(coords_xy) - 1)
    w = KNN.from_array(coords_xy, k=k)
    w.transform = "R"  # row-standardise

    g = G_Local(cell_counts, w, transform="R", permutations=permutations)
    return g.Zs, g.p_sim
