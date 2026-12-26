"""1-to-1 Python translation of `edu/utexas/sypet/util/TimeUtil.java` (commit 82cbf47)."""

from __future__ import annotations


class TimeUtil:
    """Exact port of `edu.utexas.sypet.util.TimeUtil`."""

    @staticmethod
    def computeTime(start_ns: int, end_ns: int) -> float:
        return float(end_ns - start_ns) / 1e6

    @staticmethod
    def reportTime(start_ns: int, end_ns: int, info: str) -> None:
        print(f"{info}{float(end_ns - start_ns) / 1e6}")
