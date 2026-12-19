# PROGRESS — 0_5_pyramid_3d_and_complexity_basis

- Initialized `node_0_5_pyramid_3d_and_complexity_basis` (`designation: research`) under `Planning/CORE_0.md`.
- Captured the full architectural synthesis on 2D Pyramid locality vs. 3D Pairwise Pyramid, `Upward Pyramid Collapse` (`O(N^2) -> O(N)`), the `Complexity Fund` & `Block-3D + RCG` blind-spot rotation spectrum, and all three single-Core known-optimal factoid extraction benchmark designs (`SUPPORT_3d_pyramid_and_single_core_factoid_benchmarks.md`).
- Implemented `Projects/graph_model_v2/factoid_xray_3d.py` with deterministic `--mock` mode (`CHECK_0_5_pyramid_3d_and_complexity_basis.py`) and live `Qwen/Qwen2.5-Coder-7B-Instruct` A100 4-way X-Ray benchmark (`live_factoid_xray_results.json`).

### Full-Task 5-Module Mind A/B/C (`ab_full_task_3d_basis.py`) & Research Synthesis
- Landed 2 surgical fixes in `Projects/graph_model_v2/graph_model_v2.py`: sanitized nested `=== MARKER ===` lines inside `_format_leaves_block`, and raised `QwenBackend` HTTP timeouts (`90s -> 240s`) with 3-attempt retries (`502, 503, 504, 520, 522, 524`).
- Updated `Projects/graph_model_v2/ab_full_task_3d_basis.py` for clean `K = 6` geometry (`section_size=1050`, `input_local_depth=1`, `max_ticks=4`), exact `_extract_input_intsum` + `9000`/`5000` drift checks, fixed `MockABBackend._detect_module`, and per-arm incremental checkpointing.
- Executed live 3-arm A/B/C on `Qwen/Qwen2.5-Coder-7B-Instruct` (`total_wall_time_s=9033.91s`): `block_3d` passed `8/8` on Tick 1 (`111` calls, `761.08s`), `2d` stalled at `7/8` (`1,139` calls, `4,178.18s`), and `directed_3d` degraded `4/8 -> 1/8` (`1,355` calls, `4,094.61s`); saved `Projects/graph_model_v2/live_ab_full_task_3d_results.json`.
- Authored `SUPPORT_full_task_ab_and_research_synthesis.md` (`id: qwen_graph_rcg.pyramid_3d_and_complexity_basis.support.full_task_ab_and_research_synthesis`) and extended `CHECK_0_5_pyramid_3d_and_complexity_basis.py` with deterministic mock verification for `ab_full_task_3d_basis.py` + marker sanitization.

### Default `block_3d` Adoption & `directed_3d` `z = 0` Re-Grounding (Verified)
- Wired downward `z = 0` `local_infuser` raw-leaf re-grounding into `Pyramid._forward_directed_3d`.
- Added `pyramid_basis` and `block_count` defaults to `Trinity.__init__` (`"2d"`, `4`), `Module.__init__` (`"2d"`, `4`), and `FiveModuleMind.__init__` (`input_pyramid_basis="block_3d"`, `input_block_count=4`), and preserved active basis in `Trinity.step` and `CumulativeFiveModuleMind`.
- Added `block_3d_*` / `directed_3d_*` mock handlers in `MockDeterministicBackend` and `MockMicroKVBackend`, updated `test_change1_standardized_trinity.py`, and synced state runner `graph_model_v2.py`.
- Live A100 smoke check (`live_default_block3d_and_regrounded_directed3d.json`): out-of-the-box `FiveModuleMind()` scored `7/8` first-shot (`7/8` best, `8/8` INTSUM, `200` calls, `1175.35s`); re-grounded `directed_3d` scored `4/8` first-shot (`8/8` INTSUM, `149` calls, `709.78s`).
