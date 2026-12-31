---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.build_scoped_spec_pyramid
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: build_scoped_spec_pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_2_m3c_test_authoring/node_0_5_4_2_2_0_M3CTestAuthorPyramid/node_0_5_4_2_2_0_1_build_scoped_spec_pyramid/CORE_0_5_4_2_2_0_1_build_scoped_spec_pyramid.md
super_node:
    name: M3CTestAuthorPyramid
    path: ../CORE_0_5_4_2_2_0_M3CTestAuthorPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_2_0_1 — build_scoped_spec_pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.build_scoped_spec_pyramid
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M3CTestAuthorPyramid](../CORE_0_5_4_2_2_0_M3CTestAuthorPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Scopes single-node test authoring strictly to the target node's own logical specification handle(s), the global `M1` apex handle, `1`-hop `co-node` interface connectors, and matching isolated `M1` verbatim data nodes (`@rcg/input_analysis/data/*`), reserving multi-section `UP -> DOWN` canonical `V6`/`B3`/`E4b` pyramids strictly for genuine multi-section targets so single-section nodes never trigger redundant fan-out.

## signature_and_data_shapes

```python
def build_scoped_spec_pyramid(
    self,
    target_node: Any,
    *,
    bridge: Optional[TwoRCGBridge] = None,
    backend: Any = None,
    section_latent_ids: Sequence[str] = (),
    spec_sections: Sequence[str] = (),
    grounding_latent_ids: Sequence[str] = (),
    m1_apex_id: str = "",
) -> Tuple[List[str], List[str], List[str], int, int]: ...
```

- **Inputs:** `target_node` metadata (`node_id`, `name`, `latent_id`, `sub_node_ids`), optional explicit `section_latent_ids` / `spec_sections`, `grounding_latent_ids`, and Hub `bridge`.
- **Return Tuple `(leaf_ids, slice_texts, grounding_ids, upward_levels, reprojected_count)`:**
  - `leaf_ids`: Final latent handles passed to slice emission (`1` handle for single-section nodes; `len(live_sec_ids)` `DOWN`-projected handles for multi-section nodes).
  - `slice_texts`: Aligned section hint strings (empty strings when operating purely on live handles).
  - `grounding_ids`: Live filtered handles combining `m1_apex_id`, `1`-hop `co-node` handles, and matched `@rcg/input_analysis/data/*` handles.
  - `upward_levels`: Number of `O(log N)` pairwise `UP` mix rounds executed (`0` when `len(live_sec_ids) <= 1`).
  - `reprojected_count`: Number of raw sections encoded only if zero live handles existed on `backend`.

## rcg_reads_and_writes

- **Reads:** Queries `bridge.circuit` (`ActiveRCGCircuit`, `[0_5_0_2]`) and `bridge.vault` (`[0_5_0_0]`) to verify handle liveness (`_filter_live_handles` against `backend.local_handles` / `backend.latent_store`) and gather `1`-hop `co-node` interface handles plus `@rcg/input_analysis/data/*` handles whose symbol metadata matches `target_node.name`.
- **Writes:** Does not mutate `RCG 1` disk trees; when live handles are absent and `backend.encode_batch` is available, encodes fallback section handles (`role="m3c_test_section"`) and runs `LosslessMultiBasisPyramid._chunked_mix_batch` (`max_chunk_ops=2`) with `_UP_INSTRUCTION` and `_DOWN_INSTRUCTION` for multi-section targets.

## algorithm_and_branching

1. Filter candidate `section_latent_ids` and `grounding_latent_ids` through `_filter_live_handles` so stale or non-existent handles from prior sessions are excluded cleanly.
2. Pull the node's own `latent_id`, the global `M1` apex handle (`m1_apex_id`), `1`-hop `co-node` handles from `ActiveRCGCircuit`, and matching isolated `@rcg/input_analysis/data/*` handles into the scoped grounding list (deduplicated via `_dedup_ids`).
3. If `live_sec_ids` is empty after filtering, re-encode only the node's own `spec_sections` (or single fallback `task_spec` / `node_name`) via `backend.encode_batch(..., max_vecs=0)` and increment `reprojected_count`; if `encode_batch` is unavailable, fall back to `["m3c_test_section_0"]`.
4. Branch on section cardinality:
   - **Single-Section (`len(live_sec_ids) == 1`) or `mix_batch` absent:** Return `(list(live_sec_ids), slice_texts, grounding_ids, 0, reprojected_count)` directly with zero pyramid folding overhead.
   - **Multi-Section (`len(live_sec_ids) > 1` and `callable(backend.mix_batch)`):** Execute pairwise `O(log N)` `UP` rounds using `_UP_INSTRUCTION` (`max_chunk_ops=2`, carrying odd tail handles), producing `global_apex_id`, then execute parallel `DOWN` updates using `_DOWN_INSTRUCTION` anchored at each original `sec_id` to preserve local specification invariants while injecting global context.

## edge_cases_and_invariants

- **No Unbounded Whole-Spec Fan-Out:** Single-section functions and helper methods MUST NEVER fan out across unrelated `M1` document chunks; scoping stays strictly bounded to the node's own handle(s), `M1` apex, `1`-hop `co-node`s, and matching `@rcg/input_analysis/data/*` handles.
- **Anti-Overwrite Prompt Canon:** Both `_UP_INSTRUCTION` and `_DOWN_INSTRUCTION` explicitly enforce `Conflict:` flagging and `PRIOR NOTES & DEFINITIONS` non-overwrite semantics and pass `rcg_ee.assert_lexical_purity` at import time.
- **Odd-Section Carry Stability:** When `len(cur)` is odd during an `UP` folding round, the trailing handle is carried verbatim into the next level so zero section details are dropped.

## design

```yaml
inputs:
  - name: self
    type: M3CTestAuthorPyramid
    description: "M3C test authoring engine instance."
  - name: target_node
    type: Any
    description: "Target callable OntologyNodeSpec or Hub node record."
  - name: bridge
    type: Optional[TwoRCGBridge]
    default: "None"
    kw_only: true
    description: "Active RCG Hub bridge providing M1 apex, 1-hop co-node handles, and isolated data handles."
  - name: backend
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "48-layer latent backend supporting mix_batch and encode_batch."
  - name: section_latent_ids
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Candidate logical section latent handle IDs scoped to target_node."
  - name: spec_sections
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Optional raw section hints used only when live handles are unavailable."
  - name: grounding_latent_ids
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Additional M1 apex and isolated data handle IDs."
  - name: m1_apex_id
    type: str
    default: '""'
    kw_only: true
    description: "Global M1 apex latent handle anchor."
outputs:
  name: scoped_pyramid_bundle
  type: Tuple[List[str], List[str], List[str], int, int]
  description: "Tuple of (leaf_ids, slice_texts, grounding_ids, upward_levels, reprojected_count)."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid
    name: pyramid
    contract: "LosslessMultiBasisPyramid._chunked_mix_batch"
    description: "Executes chunked pairwise UP and parallel DOWN latent mix batches for multi-section targets."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3c_test_authoring.py` (`M3CTestAuthorPyramid.build_scoped_spec_pyramid`; compat `_run_service_core_pyramid` + `_filter_live_handles`).
