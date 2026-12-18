"""---
id: qwen_graph_rcg.five_module_mind.check
---

Deterministic structural & behavioral self-test for node_0_4_five_module_mind:
1. Paradigm 1B Pyramid invariants across K = 1, 2, 3, 4, 5, 6, 7, 10 and d = 0, 1, 2, 3
   (len(down) == len(up) at every level, exact M+1 local infusion calls, K calls at base layer vs 2K-3, zero duplicates).
2. All 5 standardized Module instances alive with identical Module/Trinity classes.
3. Full multi-tick routing input -> logistics -> worker -> lab (fail) -> worker (repair) -> lab (9/9 pass) -> output.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Projects"))

from five_module_mind.five_module_mind import (
    FiveModuleMind,
    MockDeterministicBackend,
    Module,
    Pyramid,
    run_chunker_verification_hook,
)


def find_test_chunker() -> str:
    candidates = [
        Path("private_repo/GitSpaceTime/tests/test_chunker.py"),
        Path("private_repo/GitSpaceTime/tests/test_chunker.py"),
    ]
    for c in candidates:
        if c.is_file():
            return c.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Could not locate test_chunker.py in {candidates}")


def test_paradigm_1b_invariants() -> None:
    backend = MockDeterministicBackend(test_repair_loop=False)
    for k in (1, 2, 3, 4, 5, 6, 7, 10):
        text = "\n".join(f"Section {i}: MASK64 GEAR_SEED func_{i}()" for i in range(k))
        # Use section_size so slice_sections yields exactly k sections when k > 1
        sec_size = 1000 if k == 1 else max(len(line) + 1 for line in text.splitlines())
        for d_req in (0, 1, 2, 3):
            pyr = Pyramid(section_size=sec_size, local_depth=d_req)
            res = pyr.forward(text, backend, task_directive="Check invariants")
            actual_k = len(res.sections)
            assert actual_k == k, f"Expected {k} sections, got {actual_k}"
            expected_d = 0 if k <= 1 else min(d_req, k - 1)
            assert res.local_depth_used == expected_d, f"K={k}, d={d_req}: got d={res.local_depth_used}"
            assert len(res.local_up) == expected_d + 1
            assert len(res.local_down) == expected_d + 1
            for lvl in range(expected_d + 1):
                assert len(res.local_down[lvl]) == len(res.local_up[lvl]) == k - lvl
            for lvl in range(len(res.global_up)):
                assert len(res.global_down[lvl]) == len(res.global_up[lvl])
            if expected_d >= 1:
                # Base local infusion layer (last in local_infusion_calls_per_layer) must take exactly K calls (vs 2K-3)
                assert res.local_infusion_calls_per_layer[-1] == k
                expected_calls = [k - (expected_d - 1 - step) for step in range(expected_d)]
                assert res.local_infusion_calls_per_layer == expected_calls


def test_five_module_mind_routing_and_chunker() -> None:
    test_src = find_test_chunker()
    contract_path = REPO_ROOT / "Planning" / "node_0_3_chunker_rcg" / "SUPPORT_chunker_contract.md"
    spec_text = contract_path.read_text(encoding="utf-8")

    mind = FiveModuleMind(lab_tool_hook=run_chunker_verification_hook(test_src))
    for mod in mind.modules.values():
        assert isinstance(mod, Module)
    assert set(mind.modules.keys()) == {"input_module", "logistics_module", "worker_module", "lab_module", "output_module"}

    backend = MockDeterministicBackend(test_repair_loop=True)
    out = mind.run(spec_text, backend, max_ticks=12)

    visited = [entry["module"] for entry in out["trace"]]
    assert visited == [
        "input_module",
        "logistics_module",
        "worker_module",
        "lab_module",
        "worker_module",
        "lab_module",
        "output_module",
    ], f"Unexpected routing sequence: {visited}"
    assert "VERDICT: PASS" in out["final_output"]
    assert "9/9 tests passed" in out["final_output"]
    wp = out["worker_pyramid"]
    assert wp is not None and wp.local_depth_used == 2
    assert len(wp.local_down[0]) == len(wp.sections)


def test_per_layer_parallel_batching() -> None:
    backend = MockDeterministicBackend(test_repair_loop=False)
    k = 6
    text = "\n".join(f"Section {i}: MASK64 GEAR_SEED func_{i}()" for i in range(k))
    sec_size = max(len(line) + 1 for line in text.splitlines())
    res = Pyramid(section_size=sec_size, local_depth=2).forward(text, backend, task_directive="Verify per-layer batching")
    assert res.batched_steps == 8, f"Expected 8 layer batches (2 local up + 2 global up + 2 global down + 2 local down), got {res.batched_steps}"
    assert res.call_counts == {"local_up": 9, "global_up": 3, "global_down": 3, "local_down": 11}, f"Unexpected counts: {res.call_counts}"
    assert backend.batch_calls == [5, 4, 2, 1, 1, 2, 5, 6], f"Expected layer batch widths [5,4,2,1,1,2,5,6], got {backend.batch_calls}"


def main() -> None:
    test_paradigm_1b_invariants()
    test_per_layer_parallel_batching()
    test_five_module_mind_routing_and_chunker()
    print("CHECK_0_4_five_module_mind: ALL PASSED (Paradigm 1B invariants K=1..10, d=0..3 + 8-step layer batching + 5-Module repair->pass routing + 9/9 chunker tests)")


if __name__ == "__main__":
    main()
