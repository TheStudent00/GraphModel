---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.build_mix_op
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: build_mix_op
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_6_LosslessMultiBasisPyramid/node_0_5_2_0_6_0_build_mix_op/CORE_0_5_2_0_6_0_build_mix_op.md
super_node:
    name: LosslessMultiBasisPyramid
    path: ../CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_6_0 — build_mix_op

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.build_mix_op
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

Constructs one standardized 48-layer `mix_batch` operation payload dictionary (`role`, `instruction`, `inputs`, `anchor_id`, `max_vecs=0`, `recurrent_steps`, and optional per-input `attention_gains`).

## algorithm_and_behavior

1. Extract `input_ids = [h.latent_id for h in inputs]` preserving exact positional ordering.
2. Extract `anchor_id = anchor.latent_id`.
3. Resolve `steps = int(recurrent_steps or self.recurrent_steps)`.
4. Build dictionary `{"role": role, "instruction": instruction, "inputs": input_ids, "anchor_id": anchor_id, "max_vecs": 0, "recurrent_steps": steps}`.
5. When `attention_gains` is provided (sequence of floats matching `len(inputs)`), attach `"attention_gains": [float(g) for g in attention_gains]` so the Colab `attention_gain_v1` 4D KV mask modulates each input handle's log-gain cleanly.

## rcg_and_kv_invariants

- **Lossless Width (`max_vecs=0`):** Never truncates 48-layer `past_key_values` sequence length.
- **Gain-Length Parity:** If `attention_gains` is supplied and `len(attention_gains) != len(inputs)`, raise `ValueError` immediately rather than sending misaligned gain tensors to the GPU server.

## edge_cases_and_failure_modes

- **Empty `inputs`:** Raises `ValueError` (a `mix_batch` op requires at least one input KV handle).
- **Missing `.latent_id` Attribute:** Fails loudly with `AttributeError` rather than sending `None` handle IDs over HTTP.

## design

```yaml
inputs:
- name: self
  type: LosslessMultiBasisPyramid
  description: Owning pyramid instance.
- name: role
  type: str
  description: Stage role identifier ('local_up', 'global_up', 'global_down', 'local_down', 'pairwise_3d').
- name: instruction
  type: str
  description: Canonical V6/B3 prompt instruction string.
- name: inputs
  type: Sequence[Any]
  description: Non-empty ordered sequence of live 48-layer KV handles.
- name: anchor
  type: Any
  description: Anchor KV handle governing RoPE alignment and output framing.
- name: recurrent_steps
  type: Optional[int]
  default: null
  description: Override recurrent thought step count (defaults to self.recurrent_steps).
- name: attention_gains
  type: Optional[Sequence[float]]
  default: null
  kw_only: true
  description: Optional per-input 4D KV attention_gain_v1 multipliers.
outputs:
  name: mix_op
  type: Dict[str, Any]
  description: Backend-ready mix_batch operation payload dictionary.
raises:
- type: ValueError
  description: Raised if inputs is empty or attention_gains length mismatches inputs.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::LosslessMultiBasisPyramid._mix_op` (alias `build_mix_op`).
