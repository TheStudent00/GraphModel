---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_up_instruction
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: _m3a_up_instruction
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/node_0_5_4_2_0_0__m3a_up_instruction/CORE_0_5_4_2_0_0__m3a_up_instruction.md
super_node:
    name: m3a_architecture_planning
    path: ../CORE_0_5_4_2_0_m3a_architecture_planning.md
sub_nodes: []
---

# CORE 0_5_4_2_0_0 — _m3a_up_instruction

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_up_instruction
- **level:** 5
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3a_architecture_planning](../CORE_0_5_4_2_0_m3a_architecture_planning.md)

## sub_nodes

*(none — leaf node)*

## definition

Canonical upward `mix_batch` instruction factory for `M3A` (`_m3a_up_instruction`). Routes every upward Pyramid abstraction step—including Pass-1 dense sub-pyramid local-up, sub-pyramid apex synthesis, Pass-2 co-level re-clustering, Pass-2 cleanup apex unification, phase-4 surgical structural diagnosis, and in-place resplit abstraction—directly through `unified_up_instruction` (`[0_5_2_0]`), guaranteeing `100%` `V6` and `E4b` compliance with zero forbidden condensation terms or internal `PlanPlan` jargon.

## signature_and_data_shapes

```python
def _m3a_up_instruction(
    focus: str = "",
    *,
    module_identity: str = _M3A_ENGINEER_IDENTITY,
) -> str:
    ...
```
- `focus`: Optional plain-English scope clause appended as `Focus: <clause>` after the canonical `V6` stem.
- `module_identity`: Keyword-only persona string defaulting to `_M3A_ENGINEER_IDENTITY` (`"You are the lead implementation engineer in a modular engineering organization."`), with optional override `_M3A_ANALYST_IDENTITY` when analyst framing is requested.
- Return value: Single normalized plain-English instruction string ready for `latent_backend.mix_batch` ops.

## rcg_reads_and_writes

- **Reads:** Pure in-memory template construction; reads no mutable Hub state directly, relying on `unified_up_instruction` (`[0_5_2_0]`) for the locked `V6` stem and `E4b` anti-overwrite clause (`PRIOR NOTES & DEFINITIONS` handling).
- **Writes:** None (pure deterministic string builder). Downstream callers attach the emitted instruction onto `mix_batch` payloads whose output KV handles are registered into `ActiveRCGCircuit` (`[0_5_0_2]`).

## algorithm_and_branching

1. Invoke `unified_up_instruction(module_identity=module_identity)` from `pyramid` (`[0_5_2_0]`) to obtain the locked `V6` upward abstraction directive including the `E4b` anti-overwrite verification rule.
2. Coerce `focus` via `str(focus or "").strip()` so `None` or whitespace-only inputs normalize cleanly.
3. If `focus_s` is non-empty, validate/append `f"{base} Focus: {focus_s}"`; otherwise return `base` unchanged.
4. Ensure every upward `M3A` call site (`m3a_dense_subpyramid_local_up`, `m3a_dense_subpyramid_apex`, `m3a_pass2_recluster_up`, `m3a_pass2_cleanup_apex`, `m3a_phase4_surgical_diagnosis`, and resplit local-up) consumes this single helper rather than inline ad-hoc prompt strings.

## edge_cases_and_invariants

- **Zero Drift Guarantee:** Any custom `focus` suffix must preserve plain everyday Python engineering terms and never inject internal `PlanPlan` jargon, socio-familial words, or forbidden condensation words.
- **Empty Focus Stability:** Calling `_m3a_up_instruction()` with no arguments or blank whitespace returns the exact canonical `V6` string without trailing punctuation or stray spaces.
- **Deterministic Identity Propagation:** Passing `_M3A_ANALYST_IDENTITY` alters only the persona prefix handled inside `unified_up_instruction` while keeping the `V6` contraction rules invariant.

## design

```yaml
inputs:
  - name: focus
    type: str
    default: '""'
    description: "Optional plain-English focus clause appended to the canonical V6 upward instruction."
  - name: module_identity
    type: str
    default: "_M3A_ENGINEER_IDENTITY"
    kw_only: true
    description: "Plain-English role persona passed to unified_up_instruction."
outputs:
  name: instruction
  type: str
  description: "Canonical V6 upward mix_batch instruction string with optional Focus clause."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid
    name: pyramid
    contract: "Provides unified_up_instruction implementing the locked V6 + E4b upward template."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_down_instruction
    name: _m3a_down_instruction
    contract: "Peer instruction builder for canonical B3 downward mix_batch operations."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (`_m3a_up_instruction`).
