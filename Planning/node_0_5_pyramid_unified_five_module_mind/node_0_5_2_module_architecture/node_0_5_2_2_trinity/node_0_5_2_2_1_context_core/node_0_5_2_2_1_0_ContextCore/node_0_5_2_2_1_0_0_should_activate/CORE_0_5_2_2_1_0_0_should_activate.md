---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore.should_activate
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: should_activate
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_1_context_core/node_0_5_2_2_1_0_ContextCore/node_0_5_2_2_1_0_0_should_activate/CORE_0_5_2_2_1_0_0_should_activate.md
super_node:
    name: ContextCore
    path: ../CORE_0_5_2_2_1_0_ContextCore.md
sub_nodes: []
---

# CORE 0_5_2_2_1_0_0 — should_activate

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore.should_activate
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ContextCore](../CORE_0_5_2_2_1_0_ContextCore.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic zero-GPU dormancy gate returning `True` only when non-trivial prior notes, propagated `circuit.received_context`, open conflict refs, or `1`-hop RCG neighborhood handles require surfacing.

## algorithm_and_behavior

1. **Explicit Override:** If `force_activate` is `True`, return `True`.
2. **Zero-LLM Short-Circuit:** If `not self.allow_llm`, return `False`.
3. **Check Non-Trivial Context Signals (any hit returns `True`):**
   - `bool(prior_rcg_summary.strip())` or `len(prior_latent_ids) > 0`.
   - `len(context_refs) > 0` (explicit `@rcg/...` context, glossary, data, or conflict references in the incoming envelope).
   - Substantive `context_text`: `context_text.strip()` is non-empty and not the default idle sentinel `"Context: active."`.
   - Active circuit propagation: `self.circuit is not None` and `target_ref` has non-empty `received_context` or `1`-hop incident edges (`depends_on`, `specifies`, `data_for`, `conflicts_with`, `blames_sub_node`).
4. **Default Dormant:** Otherwise return `False` so `ContextCore` stays asleep with `0` GPU calls.

## rcg_and_kv_invariants

- **Pure Read-Only Predicate:** Executes in `< 0.1 ms` on CPU with zero GPU or RCG writes.

## edge_cases_and_failure_modes

- **Unbound Circuit (`self.circuit is None`):** Skips circuit check gracefully without raising `AttributeError`.
- **Empty Target Ref (`target_ref == ""`):** Evaluates remaining text/prior/ref signals cleanly.

## design

```yaml
inputs:
- name: self
  type: ContextCore
  description: Owning ContextCore instance.
- name: target_ref
  type: str
  default: ''
  kw_only: true
  description: Focal @rcg/... node URI being processed.
- name: context_text
  type: str
  default: ''
  kw_only: true
  description: Optional explicit context text.
- name: prior_rcg_summary
  type: str
  default: ''
  kw_only: true
  description: Merged canonical E4b prior-notes text.
- name: prior_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Live prior KV handle IDs.
- name: context_refs
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Explicit @rcg/... context, glossary, data, or conflict URIs.
- name: force_activate
  type: bool
  default: false
  kw_only: true
  description: Force activation for compatibility/ablation runs.
outputs:
  name: activate
  type: bool
  description: True when ContextCore must wake and run its 2D pyramid; False to stay dormant (0 GPU calls).
```

Target: `Research/pyramid_graph_model/module_arch/trinity/context_core.py::ContextCore.should_activate`.
