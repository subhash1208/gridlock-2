"""Performance benchmark script — measures key operations.

Usage::

    python scripts/benchmark.py

Benchmarks:
1. Data loading time (parquet read)
2. HDBSCAN clustering time
3. CIS scoring time
4. Temporal heatmap computation time
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


from collections.abc import Callable
from typing import Any


def benchmark_operation(name: str, func: Callable[[], Any]) -> float:
    """Time a single operation.

    Args:
        name: Human-readable operation name.
        func: Callable to benchmark.

    Returns:
        Elapsed time in seconds.
    """
    t0 = time.perf_counter()
    func()
    elapsed = time.perf_counter() - t0
    logger.info("%-30s %.3f s", name, elapsed)
    return elapsed


def main() -> None:
    """Run all benchmarks and report results."""
    logger.info("=" * 60)
    logger.info("BENCHMARK: Namma Traffic Lens")
    logger.info("=" * 60)

    results: dict[str, float] = {}

    # 1. Data loading
    from src.data.loader import load_violations
    load_violations.cache_clear()
    results["Data loading (parquet)"] = benchmark_operation(
        "Data loading (parquet)",
        lambda: load_violations(),
    )

    from src.data.loader import get_violations_df
    df = get_violations_df()
    logger.info("Dataset: %d rows x %d cols", len(df), len(df.columns))

    # 2. HDBSCAN clustering
    from src.services.hotspot_service import HotspotService
    svc = HotspotService(df)
    results["HDBSCAN clustering"] = benchmark_operation(
        "HDBSCAN clustering",
        lambda: svc.compute_clusters(),
    )

    # 3. CIS scoring
    from src.services.scoring_service import ScoringService
    scoring = ScoringService(df)
    results["CIS scoring (all zones)"] = benchmark_operation(
        "CIS scoring (all zones)",
        lambda: scoring.get_top_zones(n=15),
    )

    # 4. Temporal heatmap
    from src.services.temporal_service import TemporalService
    temporal = TemporalService(df)
    results["Temporal heatmap"] = benchmark_operation(
        "Temporal heatmap",
        lambda: temporal.compute_heatmap(),
    )

    # Summary
    logger.info("-" * 60)
    total = sum(results.values())
    logger.info("TOTAL: %.3f s", total)
    logger.info("=" * 60)

    # Performance budget check
    if total < 10.0:
        logger.info("PASS: Total under 10s performance budget")
    else:
        logger.warning("WARN: Total %.1fs exceeds 10s budget", total)


if __name__ == "__main__":
    main()
