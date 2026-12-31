---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.run_2d_stages
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: run_2d_stages
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_6_LosslessMultiBasisPyramid/node_0_5_2_0_6_2_run_2d_stages/CORE_0_5_2_0_6_2_run_2d_stages.md
super_node:
    name: LosslessMultiBasisPyramid
    path: ../CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_6_2 — run_2d_stages

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.run_2d_stages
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

Executes the complete 4-phase 2D 48-layer KV Pyramid transport: stride-1 `Local Up`, stride-2 `Global Up` to Apex, multi-level `Global Down` with `co-node` infusion, and multi-level `Local Down` anchored to Level-0 handles.

## algorithm_and_behavior

1. **Depth & Canonical Instructions:**
   - Compute `n_sec = len(l0_handles)` and effective local depth `d = min(self.local_depth, max(0, n_sec - 1))`.
   - Fetch `up_instr = unified_up_instruction(self.module_identity, "UP")` and `down_instr = unified_down_instruction(self.module_identity, "DOWN")`.
2. **Phase 1 — Stride-1 `Local Up` (`lvl = 1..d`):**
   - Start with `local_up_layers = [list(l0_handles)]`, `cur = list(l0_handles)`.
   - For each level `1..d`: mix adjacent sliding pairs `[cur[i], cur[i + 1]]` anchored on `cur[i]` for `i in range(len(cur) - 1)`; increment `counts["local_up"]` and append to `local_up_layers`.
3. **Phase 2 — Stride-2 `Global Up` (`while len(cur) > 1`):**
   - Start with `global_up_layers = [list(cur)]`.
   - Mix disjoint pairs `(cur[0], cur[1])`, `(cur[2], cur[3])`, ... anchored on `cur[i]`, carrying an unpaired trailing element directly into `cur = mixed + carry`; increment `counts["global_up"]` by `len(ops)` and append layer.
   - Set `apex_handle = cur[0]`.
4. **Phase 3 — Multi-Level `Global Down` (`lvl = len(global_up_layers) - 1` down to `1`):**
   - Start with `global_down_layers = [[apex_handle]]`, `cur_down = [apex_handle]`.
   - For each `idx, uh` in `target_up = global_up_layers[lvl - 1]`:
     - Select `above_h = cur_down[min(idx // 2, len(cur_down) - 1)]`.
     - Build `inputs = [above_h, uh]`; compute paired `co-node` index `co_idx = idx ^ 1` and append `target_up[co_idx]` if `co_idx < len(target_up)`.
     - Mix with `down_instr` anchored on `uh`; append resulting layer to `global_down_layers` and increment `counts["global_down"]`.
5. **Phase 4 — Multi-Level `Local Down` (`lvl = d` down to `1`):**
   - Start with `local_down_layers = [list(cur_down)]`.
   - For each `idx, uh` in `target_up = local_up_layers[lvl - 1]`:
     - Determine `above_list` covering the overlapping stride-1 super-windows (`[cur_down[0]]` at `idx == 0` or `m_above == 1`, `[cur_down[m_above - 1]]` at `idx >= m_above`, else `[cur_down[idx - 1], cur_down[idx]]`).
     - Assemble `inputs = [*above_list, uh]`; at `lvl == 1`, append `l0_handles[idx]` if not already present by `latent_id` and anchor strictly on `l0_handles[idx]` (otherwise anchor on `uh`).
     - Mix with `down_instr`, append to `local_down_layers`, increment `counts["local_down"]`.
6. **Return:** `(local_up_layers, global_up_layers, global_down_layers, local_down_layers, apex_handle)`.

## rcg_and_kv_invariants

- **Exact Layer Cardinality:** `len(local_down_layers[-1]) == len(l0_handles)` for every `n_sec >= 1` and `local_depth >= 0`.
- **Level-0 Anchor Preservation:** At `lvl == 1` of `Local Down`, every leaf `idx` anchors directly onto its original `l0_handles[idx]` so exact local constants/operators survive global infusion.

## edge_cases_and_failure_modes

- **`n_sec == 1`:** `d = 0`, zero `local_up`/`global_up`/`global_down`/`local_down` mix ops; returns `apex_handle = l0_handles[0]` cleanly.
- **Odd `n_sec` (e.g., 3, 5, 7):** Trailing carry element in `Global Up` is preserved without dropping and cleanly mapped by `min(idx // 2, len(cur_down) - 1)` during `Global Down`.

## design

```yaml
inputs:
- name: self
  type: LosslessMultiBasisPyramid
  description: Owning pyramid instance.
- name: l0_handles
  type: List[Any]
  description: Non-empty list of base-layer 48-layer KV handles.
- name: backend
  type: Any
  description: 48-layer KV backend exposing mix_batch.
- name: counts
  type: Dict[str, int]
  description: Mutable per-phase call counter dictionary updated in place.
outputs:
  name: stage_layers_and_apex
  type: Tuple[List[List[Any]], List[List[Any]], List[List[Any]], List[List[Any]], Any]
  description: Tuple of (local_up_layers, global_up_layers, global_down_layers, local_down_layers, apex_handle).
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::LosslessMultiBasisPyramid._run_2d_stages`.
