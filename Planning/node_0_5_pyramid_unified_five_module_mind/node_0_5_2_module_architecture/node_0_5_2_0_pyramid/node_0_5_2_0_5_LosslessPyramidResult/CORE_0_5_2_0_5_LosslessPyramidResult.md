---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessPyramidResult
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: LosslessPyramidResult
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_5_LosslessPyramidResult/CORE_0_5_2_0_5_LosslessPyramidResult.md
super_node:
    name: pyramid
    path: ../CORE_0_5_2_0_pyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_5 — LosslessPyramidResult

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessPyramidResult
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid](../CORE_0_5_2_0_pyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Immutable-contract dataclass capturing all sliced sections, full 5-stage 48-layer KV handle lineage, `apex_handle`, anchored `leaf_handles`, `3D` pairwise grid handles, relevance gains, call counts, and elapsed latency.

## algorithm_and_behavior

Defines the exact `@dataclass` return schema emitted by `LosslessMultiBasisPyramid.forward`:
- **Input & Config Fields:** `sections: List[str]`, `templated_sections: List[str]`, `basis: str`, `local_depth_used: int`, `global_depth_used: int`.
- **5-Stage 48-Layer KV Handle Lineage:**
  - `section_handles: List[Any]` (`L0` encoded handles, length `K`).
  - `local_up_layers: List[List[Any]]` (layer `0` is `L0` or `row_handles`; layers `1..d` are stride-1 sliding pairs).
  - `global_up_layers: List[List[Any]]` (stride-2 halving layers up to `[apex_handle]`).
  - `global_down_layers: List[List[Any]]` (top-down broadcast layers starting at `[apex_handle]`).
  - `local_down_layers: List[List[Any]]` (bottom-up local refinement layers ending with `leaf_handles`, plus ResNet `z=0` anchor layer in `3D` modes).
  - `apex_handle: Any` (single top-level 48-layer KV handle).
  - `leaf_handles: List[Any]` (final context-infused per-section handles, length `K`).
- **3D & Telemetry Fields:** `pairwise_grid_handles: Dict[Tuple[int, int], Any] = field(default_factory=dict)`, `relevance_gains: Dict[str, float] = field(default_factory=dict)`, `call_counts: Dict[str, int] = field(default_factory=dict)`, `elapsed_ms: float = 0.0`.

## rcg_and_kv_invariants

- **Handle Count Consistency:** `len(section_handles) == len(sections) == len(templated_sections) == len(leaf_handles) >= 1`.
- **Call Counter Keys:** `call_counts` always initializes and tracks `encode_raw`, `pairwise_3d`, `local_up`, `global_up`, `global_down`, and `local_down` so `M5` `MindsEye` telemetry (`@rcg/self/mind/*`) receives complete GPU op accounting.

## edge_cases_and_failure_modes

- **Single-Section Input (`K == 1`):** `local_depth_used == 0`, `global_depth_used == 0`, `apex_handle` and `leaf_handles[0]` both resolve cleanly to valid live KV handles.
- **2D Mode:** `pairwise_grid_handles` and `relevance_gains` default cleanly to empty dicts without mutating shared defaults.

## design

```yaml
decorator: dataclass
inputs:
- name: sections
  type: List[str]
  description: Line-aligned sliced raw sections.
- name: templated_sections
  type: List[str]
  description: Plain-English framed leaf texts sent to encode_batch.
- name: basis
  type: str
  description: Active basis ('2d', 'block_3d', 'directed_3d', or 'anchor_3d').
- name: local_depth_used
  type: int
  description: Effective stride-1 local depth executed.
- name: global_depth_used
  type: int
  description: Effective stride-2 global halving depth executed.
- name: section_handles
  type: List[Any]
  description: Initial L0 48-layer KV handles.
- name: local_up_layers
  type: List[List[Any]]
  description: Per-level handles produced during Local Up.
- name: global_up_layers
  type: List[List[Any]]
  description: Per-level handles produced during Global Up.
- name: global_down_layers
  type: List[List[Any]]
  description: Per-level handles produced during Global Down.
- name: local_down_layers
  type: List[List[Any]]
  description: Per-level handles produced during Local Down.
- name: apex_handle
  type: Any
  description: Final top-level Apex 48-layer KV handle.
- name: leaf_handles
  type: List[Any]
  description: Final downward-infused per-section 48-layer KV handles.
- name: pairwise_grid_handles
  type: Dict[Tuple[int, int], Any]
  default: field(default_factory=dict)
  description: 3D z=0 pairwise interaction KV handles keyed by (i, j).
- name: relevance_gains
  type: Dict[str, float]
  default: field(default_factory=dict)
  description: Computed 3D pair attention gains keyed by 'i<-j' (and 'sec_j' in anchor_3d).
- name: call_counts
  type: Dict[str, int]
  default: field(default_factory=dict)
  description: Per-phase backend call counts.
- name: elapsed_ms
  type: float
  default: 0.0
  description: End-to-end wall-clock execution duration in milliseconds.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::LosslessPyramidResult`.
