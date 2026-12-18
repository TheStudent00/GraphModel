"""---
id: qwen_graph_rcg.pyramid_3d_and_complexity_basis.check
---

Deterministic offline (--mock) structural & behavioral verification for
node_0_5_pyramid_3d_and_complexity_basis and Projects/graph_model_v2/factoid_xray_3d.py.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Projects" / "graph_model_v2"))

import factoid_xray_3d as xray


def check_benchmark_a_invariants() -> None:
    assert len(xray.SECTIONS) == 8, f"Expected 8 sections, got {len(xray.SECTIONS)}"
    assert len(xray.GROUND_TRUTH_FACTOIDS) == 14, (
        f"Expected 14 ground-truth factoids, got {len(xray.GROUND_TRUTH_FACTOIDS)}"
    )
    t1 = [f for f in xray.GROUND_TRUTH_FACTOIDS if f.tier == "T1"]
    t2_short = [f for f in xray.GROUND_TRUTH_FACTOIDS if f.tier == "T2_SHORT"]
    t2_long = [f for f in xray.GROUND_TRUTH_FACTOIDS if f.tier == "T2_LONG"]
    assert len(t1) == 8
    assert len(t2_short) == 2
    assert len(t2_long) == 4
    for f in t2_long:
        assert abs(f.sec_b - f.sec_a) >= 4, f"Long-range factoid {f.fid} distance < 4"


def check_mock_four_way_xray() -> None:
    results = xray.run_all_strategies(mock=True, show_progress=False)
    by_name = {r["strategy"]: r for r in results}
    assert set(by_name.keys()) == {
        "1-Core 2D Pyramid",
        "1-Core Block-3D (Unclustered)",
        "1-Core Block-3D + RCG",
        "1-Core Full-3D + Collapse",
    }

    r_2d = by_name["1-Core 2D Pyramid"]
    r_blk = by_name["1-Core Block-3D (Unclustered)"]
    r_rcg = by_name["1-Core Block-3D + RCG"]
    r_full = by_name["1-Core Full-3D + Collapse"]

    # Deterministic separation predicted by theory under adversarial |i-j|>=4 ordering
    assert r_2d["t2_long_recall"] < r_rcg["t2_long_recall"]
    assert r_blk["t2_long_recall"] < r_rcg["t2_long_recall"]
    assert r_rcg["t2_short_recall"] < r_full["t2_short_recall"]
    assert r_full["total_recall"] == 14
    assert r_full["duplicate_penalty"] == 0
    assert r_full["llm_calls"] > r_rcg["llm_calls"] >= r_blk["llm_calls"]


def check_cli_mock() -> None:
    script = REPO_ROOT / "Projects" / "graph_model_v2" / "factoid_xray_3d.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--mock", "--no-tqdm"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "1-Core Full-3D + Collapse" in proc.stdout
    assert "14/14" in proc.stdout


if __name__ == "__main__":
    check_benchmark_a_invariants()
    check_mock_four_way_xray()
    check_cli_mock()
    print("CHECK_0_5_pyramid_3d_and_complexity_basis: ALL PASSED (mock invariants & 4-way separation)")
