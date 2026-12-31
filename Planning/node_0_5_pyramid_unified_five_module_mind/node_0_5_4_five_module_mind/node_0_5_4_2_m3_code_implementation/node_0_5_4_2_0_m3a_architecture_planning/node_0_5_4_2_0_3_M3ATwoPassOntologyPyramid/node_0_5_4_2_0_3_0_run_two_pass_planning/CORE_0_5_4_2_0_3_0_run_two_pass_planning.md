---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid.run_two_pass_planning
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: run_two_pass_planning
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/node_0_5_4_2_0_3_M3ATwoPassOntologyPyramid/node_0_5_4_2_0_3_0_run_two_pass_planning/CORE_0_5_4_2_0_3_0_run_two_pass_planning.md
super_node:
    name: M3ATwoPassOntologyPyramid
    path: ../CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_0_3_0 — run_two_pass_planning

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid.run_two_pass_planning
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M3ATwoPassOntologyPyramid](../CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Primary Reference-Only entry method of `M3ATwoPassOntologyPyramid` (`run_two_pass_planning`, backing `run`/`expand`). Receives an inbound `RCGReferenceEnvelope` from `M2`'s `implementation_liaison` (`[0_5_4_1_1]`), validates it via `assert_reference_only_envelope`, dereferences `M1` `@rcg/...` references in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` alongside `ActiveRCGCircuit.received_context` and `4D` `attention_gain_v1` weights, drives Pass 1, Pass 2, `RCG 1` folder-backed `PlanPlan` emission, `RCG 2` registration, and bottom-up execution wave calculation, then emits strictly `@rcg/...` node references inside an outbound `RCGReferenceEnvelope`.

## signature_and_data_shapes

```python
def run_two_pass_planning(
    self,
    envelope: RCGReferenceEnvelope,
    *,
    planplan_dir: Optional[str | Path] = None,
    stage_checkpoint_dir: Optional[str | Path] = None,
    resume_from_pass1: bool = False,
) -> RCGReferenceEnvelope:
    ...
```
- `envelope`: Inbound `RCGReferenceEnvelope` (`receiver_module="code_builder"`, `intent="plan_architecture"`, referencing `M1` spec apex, sections, glossary, and isolated verbatim data URIs).
- Internal working bundle: `DereferencedEnvelopeBundle` (`M1` handles, `received_context`, `4D` `attention_gain_v1`), `TwoPassOntologyResult` (`root_id`, `pass1_draft_nodes`, `nodes`, `stats`, `core_files`, `check_files`, `waves_bottom_up`, `conode_alignments`).
- Return value: Validated outbound `RCGReferenceEnvelope` pointing to `@rcg/m3a/plan/<root_id>` as `target_ref` and settled `@rcg/node/...` plus bottom-up wave URIs in `ref_ids` (zero raw prose or JSON blobs).

## rcg_reads_and_writes

- **Reads (`O(1)` Dereference-on-Read):** Calls `assert_reference_only_envelope(envelope, bridge=self.rcg_bridge)` followed by `TwoRCGBridge.dereference_rcg_refs(envelope.all_refs())` (`[0_5_0_0]`) to materialize `M1` 48-layer KV section handles, `WarmHeader` metadata, `[0_5_0_3]` `attention_gain_v1` weights, and `[0_5_0_2]` multi-hop propagated `circuit.received_context`.
- **Writes (`Write-Before-Send`):** Registers every settled `OntologyNodeSpec` (`WarmHeader` + `DeepStackEntry`), `sub_node_of`, `co_node_of`, `depends_on`, and `shared_interface` `RCGConnector` edges into `RCG 2` (`_register_rcg2`), emits folder-backed `RCG 1` `CORE`/`CHECK`/`PROGRESS.md` nodes via `_emit_planplan_tree`, records bottom-up waves under `@rcg/m3a/plan/<root_id>`, and calls `build_reference_envelope(...)` only after Hub registration succeeds.

## algorithm_and_branching

1. **Inbound Gate & `O(1)` Dereference:** Validate `envelope` (`assert_reference_only_envelope`) and resolve `M1` section handles, required symbols, `received_context`, and `attention_gain_v1` via `TwoRCGBridge.dereference_rcg_refs`.
2. **Pass 1 (Apex Down + Seeding + Selective Dense Sub-Pyramids):** Unless `resume_from_pass1` restores `stage_03a_m3a_pass1.json`, run `m3a_pass1_apex_down` (`_m3a_down_instruction`), extract exact 1:1 top-level symbols (`_extract_seed_entries` + `_repair_incomplete_entries`), attach draft `sub_nodes`, and invoke `_expand_branch_pass1` / `_run_dense_subpyramid` on complex branches within `safety_max_depth` and `safety_max_nodes`.
3. **Pass 2 (Way UP Re-Clustering + Way DOWN Settling):** Run `_pass2_way_up` (co-level window mixing into `cleanup_apex`) followed by `_pass2_way_down` (merge groups, micro-collapse, OOP encapsulation, `co-node` contract alignment, and `ActiveRCGCircuit` pruning).
4. **Dual-RCG Write & Wave Scheduling:** Call `_register_rcg2` to commit settled nodes and typed connectors into `ActiveRCGCircuit`, emit folder-backed `RCG 1` files (`_emit_planplan_tree`, honoring the active ban so zero unbacked leaf flags are emitted), compute `waves_bottom_up = compute_bottom_up_waves(nodes)`, and persist `@rcg/m3a/plan/<root_id>`.
5. **Strict Envelope Reply:** Construct and return an outbound `RCGReferenceEnvelope` carrying strictly `@rcg/...` URIs.

## edge_cases_and_invariants

- **ETA Firewall & Reference-Only Enforcement:** Rejects any inbound envelope carrying raw spec strings or ETA control refs (`ReferenceOnlyViolationError`) and never leaks raw `TwoPassOntologyResult` dicts in the return packet.
- **Zero `M4` Solver Calls:** Explicitly discards any optional laboratory toolset reference (`m4_llm_calls == 0`, `debug_cycles_consumed == 0`).
- **Checkpoint Resume Determinism:** When `resume_from_pass1=True` and `stage_03a_m3a_pass1.json` exists, skips Pass-1 GPU calls while still validating Pass 2, `RCG 2` sync, and outbound envelope invariants.

## design

```yaml
inputs:
  - name: self
    type: M3ATwoPassOntologyPyramid
    description: "Active M3A planner instance wired to ActiveRCGCircuit and TwoRCGBridge."
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Validated reference-only dispatch from M2 implementation_liaison citing M1 @rcg/... URIs."
  - name: planplan_dir
    type: Optional[Union[str, Path]]
    default: "None"
    kw_only: true
    description: "Optional target directory for folder-backed RCG 1 PlanPlan tree emission."
  - name: stage_checkpoint_dir
    type: Optional[Union[str, Path]]
    default: "None"
    kw_only: true
    description: "Optional directory for Pass-1 and Pass-2 checkpoint JSON snapshots."
  - name: resume_from_pass1
    type: bool
    default: "False"
    kw_only: true
    description: "When True, reloads Pass-1 checkpoint state before executing Pass-2 settling."
outputs:
  name: plan_envelope
  type: RCGReferenceEnvelope
  description: "Write-Before-Send validated envelope referencing @rcg/m3a/plan/<root_id> and settled @rcg/... nodes."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if inbound or outbound envelope violates reference-only or Write-Before-Send rules."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Validates inbound M2 liaison dispatch and outbound M3A reply envelopes."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._expand_branch_pass1
    name: _expand_branch_pass1
    contract: "Executes Pass-1 branch decomposition and Turn-10 depends_on deduplication."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._pass2_way_down
    name: _pass2_way_down
    contract: "Settles Pass-2 ontology, aligns co-node contracts, and prunes merged sub_nodes."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (`M3ATwoPassOntologyPyramid.run_two_pass_planning`).
