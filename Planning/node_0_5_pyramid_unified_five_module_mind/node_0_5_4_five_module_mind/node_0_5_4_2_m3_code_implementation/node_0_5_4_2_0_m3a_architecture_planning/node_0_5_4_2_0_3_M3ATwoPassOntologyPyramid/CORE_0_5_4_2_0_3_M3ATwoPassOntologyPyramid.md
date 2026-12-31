---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: M3ATwoPassOntologyPyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/node_0_5_4_2_0_3_M3ATwoPassOntologyPyramid/CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md
super_node:
    name: m3a_architecture_planning
    path: ../CORE_0_5_4_2_0_m3a_architecture_planning.md
sub_nodes:
    - name: run_two_pass_planning
      path: node_0_5_4_2_0_3_0_run_two_pass_planning/CORE_0_5_4_2_0_3_0_run_two_pass_planning.md
    - name: _expand_branch_pass1
      path: node_0_5_4_2_0_3_1__expand_branch_pass1/CORE_0_5_4_2_0_3_1__expand_branch_pass1.md
    - name: _pass2_way_down
      path: node_0_5_4_2_0_3_2__pass2_way_down/CORE_0_5_4_2_0_3_2__pass2_way_down.md
    - name: diagnose_node_failure_pyramid
      path: node_0_5_4_2_0_3_3_diagnose_node_failure_pyramid/CORE_0_5_4_2_0_3_3_diagnose_node_failure_pyramid.md
---

# CORE 0_5_4_2_0_3 — M3ATwoPassOntologyPyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3a_architecture_planning](../CORE_0_5_4_2_0_m3a_architecture_planning.md)

## sub_nodes

- [run_two_pass_planning](node_0_5_4_2_0_3_0_run_two_pass_planning/CORE_0_5_4_2_0_3_0_run_two_pass_planning.md) — Dereferences `implementation_liaison` `RCGReferenceEnvelope`, orchestrates Pass 1 + Pass 2 + `RCG 1`/`RCG 2` registration + waves, and emits strictly `@rcg/...` refs.
- [_expand_branch_pass1](node_0_5_4_2_0_3_1__expand_branch_pass1/CORE_0_5_4_2_0_3_1__expand_branch_pass1.md) — Pass-1 scoped branch expansion + Turn-10 fix dropping duplicate `co-node`/`super_node` proposals in favor of typed `depends_on` `RCGConnector` edges.
- [_pass2_way_down](node_0_5_4_2_0_3_2__pass2_way_down/CORE_0_5_4_2_0_3_2__pass2_way_down.md) — Pass-2 settling into `20`–`40`-line `sub_nodes` with complete signatures, OOP encapsulation, `co-node` alignment, and deterministic `ActiveRCGCircuit` merge pruning.
- [diagnose_node_failure_pyramid](node_0_5_4_2_0_3_3_diagnose_node_failure_pyramid/CORE_0_5_4_2_0_3_3_diagnose_node_failure_pyramid.md) — Produces advisory structural failure diagnoses (`DIRECT=0.30`, separated from `Rung 0` `M4` witnesses), written into `[0_5_0]` and returned by `@rcg/...` ref.

## definition

Primary `M3A` Two-Pass Ontology Pyramid orchestrator class (`M3ATwoPassOntologyPyramid`) replacing blind external DFS decomposition with continuous 48-layer KV Latent-ese planning and advisory structural failure diagnosis. Wired directly into the Central Active `Reflective Call Graph` Hub (`[0_5_0]`), it consumes `implementation_liaison` `RCGReferenceEnvelope` handoffs via `O(1)` `TwoRCGBridge.dereference_rcg_refs`, executes Pass 1 (seeding + dense sub-pyramids + Turn-10 `depends_on` deduplication) and Pass 2 (upward re-clustering + downward settling + `ActiveRCGCircuit` merge pruning + OOP encapsulation), writes settled structures and folder-backed `PlanPlan` trees (`RCG 1` + `RCG 2`), and replies strictly by `@rcg/...` ref.

## signature_and_data_shapes

```python
class M3ATwoPassOntologyPyramid:
    def __init__(
        self,
        latent_backend: Any,
        rcg_circuit: Optional[ActiveRCGCircuit] = None,
        rcg_bridge: Optional[Any] = None,
        safety_max_depth: int = 16,
        safety_max_nodes: int = 128,
        recurrent_steps: int = 4,
        max_resplit_children: int = 3,
        max_resplit_depth: int = 1,
        max_total_resplit_nodes: int = 6,
    ) -> None:
        ...
```
- Internal state tracks `self.latent_backend`, `self.rcg_circuit`, `self.rcg_bridge`, clamped safety bounds (`safety_max_depth >= 3`, `safety_max_nodes >= 16`, `recurrent_steps >= 1`), `self._resplit_nodes_added`, `self._nodes: Dict[str, OntologyNodeSpec]`, and `self._last_root_id: Optional[str]`.

## rcg_reads_and_writes

- **Reads:** Dereferences `RCGReferenceEnvelope` URIs via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) to fetch live `RCG 2` handles, `M1` section handles, `4D` `attention_gain_v1` weights (`[0_5_0_3]`), and `ActiveRCGCircuit.received_context` (`[0_5_0_2]`); attaches `<1 ms` front-door prior notes via `_apply_front_door_context` with `source_node_id="@rcg/m3a"`.
- **Writes:** Registers `OntologyNodeSpec` headers and `sub_node_of`, `co_node_of`, `depends_on`, `shared_interface`, and `falsifies` `RCGConnector` edges into `ActiveRCGCircuit` (`[0_5_0_2]`) and `RCG 1` folder-backed `CORE`/`CHECK`/`PROGRESS.md` artifacts before emitting any outbound `RCGReferenceEnvelope`.

## edge_cases_and_invariants

- **Zero `M4` Execution Inside `M3A`:** `M3A` executes purely in `M3` (`debug_cycles_consumed == 0`, `internal_prose_handoffs == 0`), never invoking `M4` laboratory solvers.
- **Strict Folder-Backed `PlanPlan` Emission:** Under the active ban, `_emit_planplan_tree` creates a dedicated folder (`CORE`, `CHECK`, `PROGRESS.md`) for every settled node.
- **Resplit Budget Guard:** `max_resplit_depth` and `max_total_resplit_nodes` prevent unbounded re-splitting during Phase-4 structural repair.

## design

```yaml
inputs:
  - name: latent_backend
    type: Any
    description: "48-layer KV latent backend providing encode_batch, mix_batch, and generate."
  - name: rcg_circuit
    type: Optional[ActiveRCGCircuit]
    default: "None"
    description: "Shared ActiveRCGCircuit hub; initialized empty if omitted."
  - name: rcg_bridge
    type: Optional[Any]
    default: "None"
    description: "TwoRCGBridge instance for O(1) dereferencing, KV projection, and front-door scanning."
  - name: safety_max_depth
    type: int
    default: "16"
    description: "Upper bound on Pass-1 tree depth (clamped >= 3)."
  - name: safety_max_nodes
    type: int
    default: "128"
    description: "Upper bound on planned nodes (clamped >= 16)."
  - name: recurrent_steps
    type: int
    default: "4"
    description: "Default latent mixing recurrence depth (clamped >= 1)."
  - name: max_resplit_children
    type: int
    default: "3"
    description: "Maximum sub_nodes emitted by a single in-place structural resplit."
  - name: max_resplit_depth
    type: int
    default: "1"
    description: "Maximum nested resplit depth per branch."
  - name: max_total_resplit_nodes
    type: int
    default: "6"
    description: "Global resplit node budget across one run."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "Supplies TwoRCGBridge.dereference_rcg_refs, translate_node_to_rcg2, and front-door scanning."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Supplies ActiveRCGCircuit for WarmHeader, typed RCGConnector edges, and received_context."
sub_nodes:
  - run_two_pass_planning
  - _expand_branch_pass1
  - _pass2_way_down
  - diagnose_node_failure_pyramid
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (`M3ATwoPassOntologyPyramid`).
