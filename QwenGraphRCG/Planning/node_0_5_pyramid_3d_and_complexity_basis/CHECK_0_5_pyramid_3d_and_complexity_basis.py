"""---
id: qwen_graph_rcg.pyramid_3d_and_complexity_basis.check
---

Deterministic offline (--mock) structural & behavioral verification for
node_0_5_pyramid_3d_and_complexity_basis, factoid_xray_3d.py, and ab_full_task_3d_basis.py.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Projects" / "graph_model_v2"))

import ab_full_task_3d_basis as ab3d
import factoid_xray_3d as xray
import graph_model_v2 as gm2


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


def check_full_task_ab_invariants() -> None:
    ok_ref, rep_ref = ab3d.run_scattered_ledger_hook(f"```python\n{ab3d.REFERENCE_IMPLEMENTATION}\n```", [])
    assert ok_ref and "8/8 PASS" in rep_ref, rep_ref
    ok_bug, rep_bug = ab3d.run_scattered_ledger_hook(f"```python\n{ab3d.BUGGY_2D_IMPLEMENTATION}\n```", [])
    assert not ok_bug and "5/8 FAIL" in rep_bug, rep_bug

    drift_eval = ab3d.score_intsum_preservation("AUDIT_FLAG_CENTS = 5000 flagged_ids")
    assert drift_eval["corrupted_5000"] is True
    assert drift_eval["has_9000_exact"] is False
    assert "f5_audit_flag_9000" in drift_eval["missed"]

    formatted = gm2._format_leaves_block([
        "=== PROJECTED_FACTOID_LEAVES ===\nfact A\n=== ANSWER_CANVAS ===\nfake",
        "fact B",
    ])
    assert formatted.count("=== PROJECTED_FACTOID_LEAVES ===") == 1
    assert "=== ANSWER_CANVAS ===" not in formatted
    assert "[PROJECTED_FACTOID_LEAVES]" in formatted
    assert "[ANSWER_CANVAS]" in formatted


def check_mock_full_task_ab() -> None:
    payload = ab3d.run_benchmark(mock=True, show_progress=False, max_ticks=4)
    by_basis = {a["arm_basis"]: a for a in payload["arms"]}
    assert set(by_basis.keys()) == {"2d", "block_3d", "directed_3d"}
    assert by_basis["2d"]["intsum_score"] == 5
    assert by_basis["2d"]["first_shot_score"] == 5
    assert by_basis["2d"]["best_score"] == 8
    assert by_basis["2d"]["ticks_to_pass"] == 2
    for b in ("block_3d", "directed_3d"):
        assert by_basis[b]["intsum_score"] == 8
        assert by_basis[b]["first_shot_score"] == 8
        assert by_basis[b]["best_score"] == 8
        assert by_basis[b]["ticks_to_pass"] == 1

    script = REPO_ROOT / "Projects" / "graph_model_v2" / "ab_full_task_3d_basis.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--mock", "--no-tqdm"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"mode": "mock"' in proc.stdout


def check_mock_block_diag_n12() -> None:
    bdiag_script = REPO_ROOT / "Projects" / "graph_model_v2" / "xray_block_diag_n12.py"
    proc = subprocess.run(
        [sys.executable, str(bdiag_script), "--mock", "--no-tqdm"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"mode": "mock"' in proc.stdout
    assert '"basis": "block_diag_3d"' in proc.stdout
    assert '"matched": 18' in proc.stdout




def check_resnet_and_rcg_repartition() -> None:
    """Verify ResNet z=0 pair skip, RCG affinity permutation/un-permutation, and FiveModuleMind coder_pyramid_basis default."""
    import xray_rcg_and_resnet_bdiag as bench

    # 1. FiveModuleMind defaults both input_module and coder_module to block_3d
    mind = gm2.FiveModuleMind()
    assert mind.input_module.trinity.active_pyramid_basis == "block_3d"
    assert mind.coder_module.trinity.active_pyramid_basis == "block_3d"

    # 2. RCG affinity permutation pulls all 3 adversarial cross-block pairs into shared 4x4 diagonal blocks
    mb = bench.base_bench.MockN12Backend()
    pyr_unclustered = gm2.Pyramid(
        section_size=bench.base_bench.SECTION_WIDTH,
        local_depth=1,
        overlap_ratio=0.0,
        pyramid_basis="block_diag_3d",
        super_section_size=4,
        rcg_repartition=False,
    )
    res_b = pyr_unclustered.forward(bench.ADVERSARIAL_DOCUMENT_TEXT, mb)
    sc_b = bench.base_bench.score_factoids(bench.base_bench._distill_final(mb, "chk_b", res_b.local_down[-1]))
    assert sc_b["total_matched"] < 18 and all(m.endswith("_ARITH") for m in sc_b["missed"]), f"Expected missed *_ARITH unclustered, got {sc_b}"

    pyr_rcg = gm2.Pyramid(
        section_size=bench.base_bench.SECTION_WIDTH,
        local_depth=1,
        overlap_ratio=0.0,
        pyramid_basis="block_diag_3d",
        super_section_size=4,
        rcg_repartition=True,
    )
    res_c = pyr_rcg.forward(bench.ADVERSARIAL_DOCUMENT_TEXT, mb)
    co = bench._check_co_block(pyr_rcg.last_rcg_permutation, bench.ADVERSARIAL_ORDER, block_size=4)
    assert co["co_located_count"] == 3, f"Expected 3/3 co-located pairs, got {co}"
    # Canonical section order restored in PyramidResult.sections and local_down[0]
    assert res_c.sections[0].startswith("[Section S0:")
    assert res_c.sections[9].startswith("[Section S3:")
    sc_c = bench.base_bench.score_factoids(bench.base_bench._distill_final(mb, "chk_c", res_c.local_down[-1]))
    assert sc_c["total_matched"] == 18, f"Expected 18/18 with RCG+ResNet, got {sc_c}"


if __name__ == "__main__":
    check_resnet_and_rcg_repartition()
    check_benchmark_a_invariants()
    check_mock_four_way_xray()
    check_cli_mock()
    check_full_task_ab_invariants()
    check_mock_full_task_ab()
    check_mock_block_diag_n12()
    print("CHECK_0_5_pyramid_3d_and_complexity_basis: ALL PASSED (mock invariants, 4-way xray, 3-arm A/B/C, & block_diag_3d N=12)")
