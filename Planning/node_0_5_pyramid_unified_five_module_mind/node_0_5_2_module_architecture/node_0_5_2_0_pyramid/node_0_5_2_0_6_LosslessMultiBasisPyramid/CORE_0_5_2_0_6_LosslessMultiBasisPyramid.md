---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: LosslessMultiBasisPyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_6_LosslessMultiBasisPyramid/CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md
super_node:
    name: pyramid
    path: ../CORE_0_5_2_0_pyramid.md
sub_nodes:
    - name: build_mix_op
      path: node_0_5_2_0_6_0_build_mix_op/CORE_0_5_2_0_6_0_build_mix_op.md
    - name: chunked_encode_and_mix
      path: node_0_5_2_0_6_1_chunked_encode_and_mix/CORE_0_5_2_0_6_1_chunked_encode_and_mix.md
    - name: run_2d_stages
      path: node_0_5_2_0_6_2_run_2d_stages/CORE_0_5_2_0_6_2_run_2d_stages.md
    - name: run_3d_pairwise_stages
      path: node_0_5_2_0_6_3_run_3d_pairwise_stages/CORE_0_5_2_0_6_3_run_3d_pairwise_stages.md
    - name: forward
      path: node_0_5_2_0_6_4_forward/CORE_0_5_2_0_6_4_forward.md
---

# CORE 0_5_2_0_6 — LosslessMultiBasisPyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid](../CORE_0_5_2_0_pyramid.md)

## sub_nodes

- [build_mix_op](node_0_5_2_0_6_0_build_mix_op/CORE_0_5_2_0_6_0_build_mix_op.md) — Constructs one standardized 48-layer `mix_batch` operation payload dictionary (`role`, `instruction`, `inputs`, `anchor_id`, `max_vecs=0`, `recurrent_steps`, and optional per-input `attention_gains`).
- [chunked_encode_and_mix](node_0_5_2_0_6_1_chunked_encode_and_mix/CORE_0_5_2_0_6_1_chunked_encode_and_mix.md) — Adaptive transport layer (`_chunked_encode_batch`, `_chunked_mix_batch`, `_retry_transient_backend_call`, `_is_splittable_gateway_error`) that bounds batch sizes, retries transient HTTP/timeout faults with exponential backoff, and recursively binary-splits oversized `mix_batch` chunks on gateway timeout.
- [run_2d_stages](node_0_5_2_0_6_2_run_2d_stages/CORE_0_5_2_0_6_2_run_2d_stages.md) — Executes the complete 4-phase 2D 48-layer KV Pyramid transport: stride-1 `Local Up`, stride-2 `Global Up` to Apex, multi-level `Global Down` with `co-node` infusion, and multi-level `Local Down` anchored to Level-0 handles.
- [run_3d_pairwise_stages](node_0_5_2_0_6_3_run_3d_pairwise_stages/CORE_0_5_2_0_6_3_run_3d_pairwise_stages.md) — Executes `anchor_3d`, `block_3d`, and `directed_3d` `z=0` pairwise KV interaction grids `T[i <- j]` with deterministic relevance scoring, distractor damping, row-wise binary reduction with ResNet `z=0` skip, and final 2D + anchor skip.
- [forward](node_0_5_2_0_6_4_forward/CORE_0_5_2_0_6_4_forward.md) — End-to-end 48-layer KV Pyramid entry point orchestrating front-door RCG scanning, half-lapped slicing, leaf templating, `L0` encoding, optional recurrent projection, prior KV handle attachment, and `2D`/`3D` dispatch.

## definition

Multi-basis (`2d`, `block_3d`, `directed_3d`, `anchor_3d`) 48-layer lossless KV Pyramid engine executing adaptive-chunked `encode_batch` / `mix_batch`, 4-phase 2D transport, and 3D pairwise grid collapse with ResNet `z=0` skip.

## algorithm_and_behavior

- **Constructor Validation (`__init__`):**
  - Validates `pyramid_basis in VALID_BASES` (`("2d", "block_3d", "directed_3d", "anchor_3d")`), raising `ValueError` otherwise.
  - Clamps `local_depth = max(0, int(local_depth))`, `recurrent_steps = max(1, int(recurrent_steps))`, `super_section_size = max(2, int(super_section_size))`, `project_recurrent_steps = max(0, int(project_recurrent_steps))`.
  - Sanitizes `tag_prefix` from `tag_prefix` or `module_identity` (`re.sub(r"[^A-Za-z0-9_.-]+", "_", ...).strip("_")[:40]` fallback `"pyr"`).
- **Method Decomposition (All Folder-Backed `sub_nodes`):**
  1. `build_mix_op`: builds standardized 48-layer `mix_batch` op dicts with optional `attention_gains`.
  2. `chunked_encode_and_mix`: bounds Colab HTTP payload size (`max_chunk_items=12`, `max_chunk_ops=2`), retries transient HTTP 429/502/503/504/520/522/524 and timeouts with exponential backoff, and adaptively halves failing `mix_batch` chunks on gateway timeout.
  3. `run_2d_stages`: runs full `Local Up -> Global Up -> Global Down -> Local Down` 48-layer KV transport.
  4. `run_3d_pairwise_stages`: builds the `z=0` pairwise grid `T[i <- j]`, applies distractor damping vs. relevance amplification, collapses each row via pairwise binary tree + ResNet `z=0` skip, then runs `run_2d_stages` + final anchor skip.
  5. `forward`: orchestrates front-door RCG scan, slicing, leaf templating, `L0` encoding, optional recurrent projection, prior KV handle attachment, and basis dispatch.

## rcg_and_kv_invariants

- **Lossless 48-Layer KV Transport:** Every `mix_batch` op uses `max_vecs=0` (zero lossy vector truncation) and anchors RoPE positions to `anchor.latent_id`.
- **Zero-Local-Depth Support:** When `local_depth == 0` (used by `StateCore`, `ContextCore`, and `M2` liaisons), `Local Up` and `Local Down` perform `0` mix calls and proceed directly through `Global Up -> Global Down`.

## edge_cases_and_failure_modes

- **Unsupported `pyramid_basis`:** Raises `ValueError` immediately at construction time.
- **Transient Cloudflare 524 / Gateway Timeout:** Handled inside `chunked_encode_and_mix` without dropping handles or corrupting layer ordering.

## design

```yaml
inputs:
- name: section_size
  type: int
  default: 480
  description: Target character size per sliced section.
- name: local_depth
  type: int
  default: 1
  description: Number of stride-1 local pyramid layers (>= 0).
- name: overlap_ratio
  type: float
  default: 0.5
  description: Overlap fraction between adjacent sections.
- name: pyramid_basis
  type: str
  default: 2d
  description: One of '2d', 'block_3d', 'directed_3d', 'anchor_3d'.
- name: module_identity
  type: str
  default: ''
  description: Module/liaison key or plain-English identity.
- name: recurrent_steps
  type: int
  default: 4
  description: Continuous latent thought steps per mix_batch op (>= 1).
- name: super_section_size
  type: int
  default: 4
  description: Grouping size for 3D block modes (>= 2).
- name: distractor_sim_threshold
  type: float
  default: 0.12
  description: Relevance threshold below which 3D pair gain damps to 0.02.
- name: project_recurrent_steps
  type: int
  default: 0
  description: Optional extra recurrent L0 projection steps before Up pass.
- name: tag_prefix
  type: str
  default: ''
  description: Optional handle tag prefix for GPU KV vault tracing.
raises:
- type: ValueError
  description: Raised when pyramid_basis is not in VALID_BASES.
sub_nodes:
- build_mix_op
- chunked_encode_and_mix
- run_2d_stages
- run_3d_pairwise_stages
- forward
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::LosslessMultiBasisPyramid`.
