---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.forward
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: forward
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_6_LosslessMultiBasisPyramid/node_0_5_2_0_6_4_forward/CORE_0_5_2_0_6_4_forward.md
super_node:
    name: LosslessMultiBasisPyramid
    path: ../CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_6_4 — forward

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.forward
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

End-to-end 48-layer KV Pyramid entry point orchestrating front-door RCG scanning, half-lapped slicing, leaf templating, `L0` encoding, optional recurrent projection, prior KV handle attachment, and `2D`/`3D` dispatch.

## algorithm_and_behavior

1. **Start Timer & Optional Front-Door RCG Scan:**
   - Capture `t0 = time.perf_counter()`.
   - If `bridge` is provided and exposes `attach_core_front_door_context`, derive `eff_scope = (scope_node_id or "@rcg/global").strip() or "@rcg/global"` and `eff_source` (explicit `source_node_id` or `f"@rcg/{head_tok}"` fallback `"@rcg/scanner"`), run the `<1 ms` scanner (with `TypeError` compat fallback for older 3-arg bridges), and merge idempotently via `_merge_front_door_prior`.
2. **Slice & Template Leaves:**
   - `sections = slice_half_lapped_sections(text, self.section_size, self.overlap_ratio)`.
   - `templated = [format_templated_leaf_section(sec, i, len(sections), self.module_identity, eff_prior_summary) for i, sec in enumerate(sections)]`.
3. **Encode `L0` Handles:**
   - Initialize `counts = {encode_raw: 0, pairwise_3d: 0, local_up: 0, global_up: 0, global_down: 0, local_down: 0}`.
   - Encode all templated leaves via `_chunked_encode_batch` tagged `f"{self.tag_prefix}.L0[{i}]"` and increment `counts["encode_raw"]`.
4. **Optional Recurrent `L0` Projection & Prior KV Handle Attachment:**
   - If `self.project_recurrent_steps > 0` and `backend` has `mix_batch`, run 1-input recurrent projection per `L0` handle under `unified_up_instruction(..., "L0_project")`.
   - If `eff_prior_latent_ids` is non-empty, resolve live handles from `getattr(backend, "local_handles", {})` and attach up to the top 2 live prior KV handles onto each `L0` handle under `unified_down_instruction(..., "prior_rcg_attach")` (preserving `L0` as anchor).
5. **Dispatch by `self.pyramid_basis`:**
   - If `"2d"`: call `run_2d_stages(l0_handles, backend, counts)` and return `LosslessPyramidResult(..., leaf_handles=list(local_down[-1]), elapsed_ms=...)`.
   - Else (`anchor_3d` / `block_3d` / `directed_3d`): call `run_3d_pairwise_stages(...)` and return `LosslessPyramidResult(..., leaf_handles=anchored_leaves, pairwise_grid_handles=grid_handles, relevance_gains=relevance_gains, elapsed_ms=...)`.

## rcg_and_kv_invariants

- **Read-Only Front-Door Grounding:** Front-door scanning reads glossary/prior handles from `[0_5_0_0]` (`TwoRCGBridge`) and ingests explicit new definitions into scoped glossary entries without ever overwriting explicit input facts.
- **Zero Duplicate Front-Door Attachments:** Callers passing pre-merged `prior_rcg_summary` and `bridge=None` (e.g., `LosslessTrinity.step` after per-core scanning) avoid redundant double scans.

## edge_cases_and_failure_modes

- **Stale `prior_latent_ids` Not in `backend.local_handles`:** Filtered cleanly before `mix_batch` so evicted handles never trigger backend `KeyError`.
- **Empty `text`:** Produces 1 templated section, 1 `L0` handle, and a valid `LosslessPyramidResult`.

## design

```yaml
inputs:
- name: self
  type: LosslessMultiBasisPyramid
  description: Owning pyramid instance.
- name: text
  type: str
  description: Input text payload to digest through the 48-layer KV Pyramid.
- name: backend
  type: Any
  description: 48-layer lossless KV backend exposing encode_batch and mix_batch.
- name: prior_rcg_summary
  type: str
  default: ''
  kw_only: true
  description: Optional pre-formatted prior RCG notes/glossary definitions.
- name: prior_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Optional live RCG 2 KV handle IDs to infuse at L0.
- name: evidence_sections
  type: Optional[Sequence[str]]
  default: null
  kw_only: true
  description: Optional external evidence texts for 3D pairwise bases.
- name: relevance_scorer
  type: Optional[Callable[[str, str, Any, Any], float]]
  default: null
  kw_only: true
  description: Optional pair-relevance scorer override for 3D bases.
- name: bridge
  type: Any
  default: null
  kw_only: true
  description: Optional TwoRCGBridge for <1 ms front-door scanning.
- name: exclude_node_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Node IDs excluded from front-door prior matching (prevents self-matching).
- name: scope_node_id
  type: str
  default: '@rcg/global'
  kw_only: true
  description: G3 scope anchor for glossary override isolation.
- name: source_node_id
  type: str
  default: ''
  kw_only: true
  description: Provenance node URI for auto-ingested glossary definitions.
outputs:
  name: result
  type: LosslessPyramidResult
  description: Complete multi-stage 48-layer KV handle lineage, apex, anchored leaves, and telemetry.
co_nodes:
- name: run_2d_stages
  contract: Executes 4-phase 2D transport when pyramid_basis == '2d'.
- name: run_3d_pairwise_stages
  contract: Executes 3D pairwise grid + row collapse + 2D + anchor skip.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::LosslessMultiBasisPyramid.forward`.
