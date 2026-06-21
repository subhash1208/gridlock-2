"""Pure HDBSCAN clustering functions for spatial violation data.

Contains zero I/O operations and zero side effects.  Accepts pre-computed
coordinate arrays and returns cluster label arrays.  All algorithm parameters
are explicit function arguments — no hidden state, no config reads.
"""

import hdbscan
import numpy as np


def run_hdbscan(
    coords_rad: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: int = 3,
    metric: str = "haversine",
) -> np.ndarray:
    """Run HDBSCAN clustering on pre-computed radian coordinates.

    Uses the standalone ``hdbscan`` package (not scikit-learn's built-in) for
    better performance on high-density urban datasets with varying spatial
    density across central and suburban zones.

    Args:
        coords_rad: Array of shape (n, 2) with [lat_rad, lon_rad] per row.
            Coordinates must already be converted to radians via
            ``numpy.radians``.
        min_cluster_size: Minimum number of points to form a cluster.
            Smaller values detect finer-grained hotspots; larger values
            reduce noise at the cost of missing small clusters.
            Reduced to 5 (from 15) for better sensitivity on Bengaluru's
            suburban zones with sparse violation density.
        min_samples: Controls the conservativeness of cluster membership.
            Lower values make the algorithm more willing to admit border
            points; higher values produce more compact, confident clusters.
            Defaults to 3 for balanced sensitivity on Bengaluru data.
        metric: Distance metric passed to HDBSCAN.  Default ``"haversine"``
            is required for radian-encoded lat/lon coordinates.

    Returns:
        Integer array of shape (n,) with cluster labels.  Label ``-1``
        indicates noise (no cluster assigned).
    """
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
        core_dist_n_jobs=1,
    )
    return clusterer.fit_predict(coords_rad)
