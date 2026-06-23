"""Pure temporal pattern functions for violation time series analysis.

Contains zero I/O operations and zero side effects.  All functions accept
numpy arrays and return numpy arrays or plain Python lists.  No config reads,
no logging of business events.
"""

import numpy as np
import ruptures as rpt


def compute_hourly_heatmap(
    hours: np.ndarray,
    days_of_week: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a 24×7 violation heatmap matrix from hour and day-of-week arrays.

    When ``weights`` is None, counts violations per cell (raw count heatmap).
    When ``weights`` is provided, sums the weight values per cell — enabling
    PCU-weighted heatmaps where a bus (3.0 PCU) counts 3× more than a
    motorcycle (0.6 PCU) for actual road capacity consumed.

    Uses ``numpy.bincount`` for an O(n) vectorised aggregation.  Entries
    outside the valid range [0–23] for hours or [0–6] for days are silently
    discarded.

    Args:
        hours: 1-D integer array of hour-of-day values [0, 23].
        days_of_week: 1-D integer array of day-of-week values [0, 6], where
            0 = Monday and 6 = Sunday (ISO weekday convention).
        weights: Optional 1-D float array of per-record weights (e.g. PCU
            values from ``PCU_WEIGHTS``).  Same length as hours/days_of_week.
            If None, each record contributes 1.0 (equivalent to counting).

    Returns:
        2-D float array of shape (24, 7).  Row index = hour of day,
        column index = day of week (Monday = 0, Sunday = 6).
        Values are sums of weights (or counts when weights is None).
    """
    h = np.asarray(hours, dtype=np.int64)
    d = np.asarray(days_of_week, dtype=np.int64)

    valid = (h >= 0) & (h <= 23) & (d >= 0) & (d <= 6)
    flat_idx = h[valid] * 7 + d[valid]

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)[valid]
        sums = np.bincount(flat_idx, weights=w, minlength=24 * 7)
    else:
        sums = np.bincount(flat_idx, minlength=24 * 7).astype(np.float64)

    return sums.reshape(24, 7)


def detect_change_points(
    daily_counts: np.ndarray,
    penalty: float | None = None,
    model: str = "l2",
) -> list[int]:
    """Detect change points in a daily count series using PELT.

    Wraps ``ruptures.Pelt`` with the specified cost model.  The signal is
    automatically reshaped to the (n, 1) format required by ruptures.

    When *penalty* is ``None`` (the default), an adaptive penalty of
    ``log(n) × σ²`` is computed from the signal's length and variance.
    This outperforms a fixed penalty on count data with heterogeneous
    variance across Bengaluru zones.

    Args:
        daily_counts: 1-D array of daily violation counts (any numeric dtype).
            Must contain at least 1 observation; ruptures handles short
            series internally.
        penalty: PELT penalty parameter.  Higher values yield fewer change
            points (smoother segmentation).  Lower values detect more
            breakpoints but may over-segment.  ``None`` triggers the
            adaptive ``log(n) × σ²`` heuristic.
        model: Ruptures cost model string.  ``"l2"`` (default) is optimal
            for count data with a Gaussian noise assumption.  Alternatives:
            ``"rbf"``, ``"l1"``, ``"normal"``.

    Returns:
        List of integer indices marking the end of each detected segment,
        following the ruptures convention where the last element always
        equals ``len(daily_counts)``.
    """
    signal = np.asarray(daily_counts, dtype=float).reshape(-1, 1)

    # Adaptive penalty if not specified: log(n) × variance
    if penalty is None:
        n = len(signal)
        variance = float(np.var(signal))
        penalty = float(np.log(n) * variance) if variance > 0 else 10.0

    algo = rpt.Pelt(model=model).fit(signal)
    return algo.predict(pen=penalty)
