---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.core.CoreFrontDoorBundle
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: CoreFrontDoorBundle
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_1_core/node_0_5_2_1_0_CoreFrontDoorBundle/CORE_0_5_2_1_0_CoreFrontDoorBundle.md
super_node:
    name: core
    path: ../CORE_0_5_2_1_core.md
sub_nodes: []
---

# CORE 0_5_2_1_0 — CoreFrontDoorBundle

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.core.CoreFrontDoorBundle
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [core](../CORE_0_5_2_1_core.md)

## sub_nodes

*(none — leaf node)*

## definition

Structured dataclass returned by `LosslessCore.attach_front_door_and_gains`, bundling dereferenced `@rcg/...` records, merged canonical `E4b` prior notes, deduplicated `RCG 2` `latent_ids`, per-slot 7-axis certainty reports, and `4D` `attention_gain_v1` weights.

## algorithm_and_behavior

Fields of `@dataclass class CoreFrontDoorBundle`:
- `resolved_refs: Dict[str, Dict[str, Any]]`: `O(1)` dereferenced `Reflective Call Graph` node records keyed by `@rcg/...` URI.
- `prior_notes_block: str`: idempotently merged canonical `--- PRIOR NOTES & DEFINITIONS ---` block with `E4b` caveat.
- `latent_ids: List[str]`: ordered deduplicated live `RCG 2` 48-layer KV handle IDs attached from dereferenced refs and front-door matches.
- `certainty_scores: Dict[str, Dict[str, Any]]`: per-ref 7-axis mechanical certainty outputs from `[0_5_0_3]` (`evaluate_multi_axis_input_certainty`).
- `attention_gains: Dict[str, float]`: per-ref smooth `4D` KV `attention_gain_v1` multipliers computed by `certainty_to_attention_gain`.
- `front_door_scan: Dict[str, Any]`: raw `<1 ms` scanner telemetry (`matched_glossary_terms`, `matched_concepts`, `ingested_definitions`, `elapsed_ms`).

## rcg_and_kv_invariants

- **Key Alignment:** Every URI in `attention_gains` exists in `resolved_refs` or `front_door_scan["matched_node_ids"]` and carries a strictly positive finite float gain.
- **No Raw Envelope Leaks:** `CoreFrontDoorBundle` lives strictly inside the receiving core's local execution scope and is never serialized into outbound inter-module envelopes.

## edge_cases_and_failure_modes

- **No Matched Priors or Refs:** Returns empty dicts/lists and `prior_notes_block == ""` with zero exceptions.

## design

```yaml
decorator: dataclass
inputs:
- name: resolved_refs
  type: Dict[str, Dict[str, Any]]
  default: field(default_factory=dict)
  description: Dereferenced @rcg/... records from TwoRCGBridge.
- name: prior_notes_block
  type: str
  default: ''
  description: Canonical deduplicated E4b prior-notes block.
- name: latent_ids
  type: List[str]
  default: field(default_factory=list)
  description: Deduplicated live RCG 2 KV handle IDs.
- name: certainty_scores
  type: Dict[str, Dict[str, Any]]
  default: field(default_factory=dict)
  description: Per-ref 7-axis certainty evaluations.
- name: attention_gains
  type: Dict[str, float]
  default: field(default_factory=dict)
  description: Per-ref 4D KV attention_gain_v1 multipliers.
- name: front_door_scan
  type: Dict[str, Any]
  default: field(default_factory=dict)
  description: Front-door scanner hit telemetry.
```

Target: `Research/pyramid_graph_model/module_arch/core.py::CoreFrontDoorBundle`.
