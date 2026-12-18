---
id: qwen_graph_rcg.pyramid_3d_and_complexity_basis
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: research
sub_nodes: []
node:
    name: pyramid_3d_and_complexity_basis
    path: QwenGraphRCG/Planning/node_0_5_pyramid_3d_and_complexity_basis/CORE_0_5_pyramid_3d_and_complexity_basis.md
super_node:
    name: qwen_graph_rcg
    path: ../CORE_0.md
---

# CORE 0_5 — pyramid_3d_and_complexity_basis


## sub_nodes

No sub_nodes (leaf `designation: research` node). Supporting material lives in [SUPPORT_3d_pyramid_and_single_core_factoid_benchmarks.md](SUPPORT_3d_pyramid_and_single_core_factoid_benchmarks.md), verified deterministically by [CHECK_0_5_pyramid_3d_and_complexity_basis.py](CHECK_0_5_pyramid_3d_and_complexity_basis.py) against [factoid_xray_3d.py](../../Projects/graph_model_v2/factoid_xray_3d.py) and live A100 results in [SUPPORT_live_factoid_xray_results.md](SUPPORT_live_factoid_xray_results.md) (raw JSON at `../../Projects/graph_model_v2/live_factoid_xray_results.json`).

## definition

Research synthesis and live single-Core empirical X-Ray addressing the **2D Section Pyramid Locality Assumption**:

1. **3D Pairwise Pyramid (`O(N^2)` Table Base):** Lifts the 1D section stack `[S_0, ..., S_{N-1}]` to a 2D pairwise table of cells `(i, j)` with vertical `2x2 -> 1` mixing and `1 -> 2x2` downward infusion so distant non-adjacent pairs interact at full `z = 0` resolution before summarization. Recommends **Symmetric `{i, j}` upper-triangle (`N(N-1)/2` cells)** for upward 3D synthesis (halving base cost), projected into row `i`'s `N - 1` incident pair cells `{min(i, j), max(i, j)}` (`j != i`) for Collapse.
2. **Upward Pyramid Collapse (`O(N^2) -> O(N)`):** Replaces lossy `argmax_j` max-pooling with **`N` parallel 1D upward-only Pyramids** (one per row `i` over all `N - 1` pairs touching `i` -> `Apex_i = S'[i]`), reusing the universal Pyramid operator with zero arbitrary pooling heuristics.
3. **Complexity Fund & Block-3D Pyramid Basis:** Unifies `0D` (`1` call), `2D` (`O(N)`), `Block-3D` (`B` super-sections of size `M = N / B` at `O(N^2 / B)` plus an optional `B x B` inter-super-section 3D apex pyramid and **`RCG` Clustering Distance re-partitioning** to rotate cross-block blind spots into shared super-sections), and `Full-3D` (`O(N^2)`), framing learned meta-control as maximizing expected uncertainty reduction per unit of `Request.fund`.
4. **Three Single-Core Known-Optimal Factoid Extraction Benchmarks:** Benchmark A (Planted Tier-1 local + Tier-2 cross-section relational factoids under adversarial `|i - j| >= 4` ordering), Benchmark B (Multi-Clue Deductive Grid), and Benchmark C (Scrambled Settled `PlanPlan` Mini-Repo Reconstruction).
