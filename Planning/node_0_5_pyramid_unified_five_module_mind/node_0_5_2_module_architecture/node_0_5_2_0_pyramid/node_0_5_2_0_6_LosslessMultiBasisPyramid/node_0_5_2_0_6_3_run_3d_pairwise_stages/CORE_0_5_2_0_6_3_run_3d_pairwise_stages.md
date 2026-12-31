---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.run_3d_pairwise_stages
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: run_3d_pairwise_stages
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_6_LosslessMultiBasisPyramid/node_0_5_2_0_6_3_run_3d_pairwise_stages/CORE_0_5_2_0_6_3_run_3d_pairwise_stages.md
super_node:
    name: LosslessMultiBasisPyramid
    path: ../CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_6_3 — run_3d_pairwise_stages

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.run_3d_pairwise_stages
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [LosslessMultiBasisPyramid](../CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Executes `anchor_3d`, `block_3d`, and `directed_3d` `z=0` pairwise KV interaction grids `T[i <- j]` with deterministic relevance scoring, distractor damping, row-wise binary reduction with ResNet `z=0` skip, and final 2D + anchor skip.

## algorithm_and_behavior

1. **Evidence Handle Preparation:**
   - If `evidence_sections` is provided, format each via `format_templated_leaf_section(..., f"{self.module_identity}.evidence", eff_prior_summary)` and encode via `_chunked_encode_batch` (incrementing `counts["encode_raw"]`). Otherwise reuse `ev_handles = l0_handles` and `ev_secs = sections`.
2. **`z=0` Pairwise Grid Scoring & Mixing:**
   - Select `row_indices = [0]` when `pyramid_basis == "anchor_3d"`, else `list(range(len(l0_handles)))`.
   - For each `(i, j)` (skipping self-pair `i == j` when `evidence_sections is None`):
     - Compute `score = relevance_scorer(sections[i], ev_secs[j], l0_handles[i], ev_handles[j])` if supplied, else deterministic `_compute_pair_relevance`: `0.45 * max(0.0, cosine_sim(compute_key_sig64(sec_i), compute_key_sig64(sec_j))) + 0.55 * (|toks_i & toks_j| / min(|toks_i|, |toks_j|))` over non-stop technical tokens `[A-Za-z_][A-Za-z0-9_]{2,}`.
     - Map to gain: `0.02` if `score < self.distractor_sim_threshold`, else `min(2.0, round(1.0 + score, 6))`. Record `relevance_gains[f"{i}<-{j}"] = gain` (plus `f"sec_{j}"` in `anchor_3d`).
     - Queue `build_mix_op("pairwise_3d", up_instr, [l0_handles[i], ev_handles[j]], l0_handles[i], attention_gains=[1.0, gain])`.
   - Execute via `_chunked_mix_batch`, populate `grid_handles[(i, j)]`, increment `counts["pairwise_3d"]`.
3. **Row-Wise Reduction (`_reduce_pairwise_list` + ResNet `z=0` Skip):**
   - For each row `i in range(len(l0_handles))`: select active pairs with `gain > 0.05` (fallback to all available pairs for row `i` if all were damped; fallback to `l0_handles[i]` if row `i` has no grid entries, e.g., rows `1..K-1` in `anchor_3d`).
   - Binary-reduce `active_j` pairwise anchored on `l0_handles[i]`, then apply an explicit ResNet `z=0` skip mix `[reduced_row, l0_handles[i]] -> anchor=l0_handles[i]`.
4. **2D Pass & Final ResNet `z=0` Anchor Skip:**
   - Run `run_2d_stages(row_handles, backend, counts)`.
   - Mix each final leaf `lh` in `local_down[-1]` against its original `l0_handles[idx]` under `unified_down_instruction(..., "resnet_z0_anchor_skip")` anchored on `l0_handles[idx]`, append to `local_down`, and increment `counts["local_down"]`.

## rcg_and_kv_invariants

- **Distractor Suppression (`gain = 0.02`):** Low-relevance pairs are damped to `0.02` and filtered (`gain > 0.05`) before row reduction so irrelevant evidence cannot drown focal anchors.
- **Double ResNet `z=0` Protection:** Original `l0_handles[i]` anchors both row collapse and final leaf output, preventing multi-hop latent drift.

## edge_cases_and_failure_modes

- **All Pairs Below Threshold:** Row reduction falls back gracefully to all available pairs in row `i` rather than dropping all evidence.
- **Single Section with No External Evidence:** `pair_ops` is empty (`0` pairwise calls), `row_handles` equals `l0_handles`, and 2D + anchor skip complete cleanly.

## design

```yaml
inputs:
- name: self
  type: LosslessMultiBasisPyramid
  description: Owning pyramid instance.
- name: sections
  type: List[str]
  description: Raw sliced focal sections.
- name: l0_handles
  type: List[Any]
  description: Encoded L0 focal KV handles.
- name: backend
  type: Any
  description: 48-layer KV backend.
- name: counts
  type: Dict[str, int]
  description: Mutable per-phase call counter dict.
- name: eff_prior_summary
  type: str
  default: ''
  description: Merged canonical E4b prior-notes block for evidence framing.
- name: evidence_sections
  type: Optional[Sequence[str]]
  default: null
  description: Optional external evidence texts (defaults to self-pairing sections).
- name: relevance_scorer
  type: Optional[Callable[[str, str, Any, Any], float]]
  default: null
  description: Optional custom pair-relevance scorer returning score in [0, 1].
outputs:
  name: stages_and_grid
  type: Tuple[List[List[Any]], List[List[Any]], List[List[Any]], List[List[Any]], Any, List[Any], Dict[Tuple[int,
    int], Any], Dict[str, float]]
  description: Tuple of (local_up, global_up, global_down, local_down, apex, anchored_leaves, grid_handles,
    relevance_gains).
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::LosslessMultiBasisPyramid.{_reduce_pairwise_list,run_3d_pairwise_stages}`.
