---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m3a_architecture_planning
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/CORE_0_5_4_2_0_m3a_architecture_planning.md
super_node:
    name: m3_code_implementation
    path: ../CORE_0_5_4_2_m3_code_implementation.md
sub_nodes:
    - name: _m3a_up_instruction
      designation: code (function)
      has_core: false
    - name: _m3a_down_instruction
      designation: code (function)
      has_core: false
    - name: _normalize_subnode_entries
      designation: code (function)
      has_core: false
    - name: M3ATwoPassOntologyPyramid
      designation: code (class)
      has_core: false
    - name: _expand_branch_pass1
      designation: code (method)
      has_core: false
    - name: _pass2_way_down
      designation: code (method)
      has_core: false
    - name: diagnose_node_failure_pyramid
      designation: code (method)
      has_core: false
---

# CORE 0_5_4_2_0 — m3a_architecture_planning

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3_code_implementation](../CORE_0_5_4_2_m3_code_implementation.md)

## sub_nodes

- _m3a_up_instruction — code (function) *(has_core: false)*
- _m3a_down_instruction — code (function) *(has_core: false)*
- _normalize_subnode_entries — code (function) *(has_core: false)*
- M3ATwoPassOntologyPyramid — code (class) *(has_core: false)*
- _expand_branch_pass1 — code (method) *(has_core: false)*
- _pass2_way_down — code (method) *(has_core: false)*
- diagnose_node_failure_pyramid — code (method) *(has_core: false)*

## definition

`M3A` Two-Pass Ontology Pyramid planner and advisory structural failure diagnoser (`Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py`; compat `m3a_two_pass_ontology_pyramid.py`). Replaces ad-hoc external DFS planning with a two-pass neural Pyramid: `Pass 1` seeds top-level components from `M1` section handles and expands dense branches through scoped local sub-pyramids, while `Pass 2` performs side-by-side upward re-clustering and downward settling into cohesive `20`–`40`-line `sub_nodes` with aligned `co-node` contracts ready for deterministic `RCG 1` `PlanPlan` emission and bottom-up wave synthesis.

## prompt_and_lexical_invariants

1. **Canonical `V6` / `B3` / `E4b` Mix Instructions:** Every `mix_batch` operation inside `M3A` (Pass-1 apex down, seed bind, dense sub-pyramid up/down, Pass-2 re-cluster up, cleanup apex, settle down, diagnosis, and resplit sub-pyramid) routes through `_m3a_up_instruction` and `_m3a_down_instruction`, which delegate directly to `unified_up_instruction` / `unified_down_instruction` in `pyramid` (`[0_5_2_0]`). Zero `"summary"` / `"summarize"` / `"summaries"` wording appears anywhere.
2. **Pure Plain-English LLM Prompts & Backward-Compatible Parsing:** All system and user prompts (`_PASS1_BOUNDARY_SYS`, `_PASS2_SETTLE_SYS`, `_DIAG_SYS`, root/branch/repair/settle/diagnosis/resplit prompts) strip `100%` of internal `PlanPlan` and pipeline jargon (`sub_nodes`, `has_core`, `in_file`, `is_dense`, `co_node_contracts`, `Phase-4`, `Pass-2`, `super_node`, `co-node`). Prompts use lean plain-English YAML keys (`parts`, `needs_subparts`, `description`, `shared_interfaces`, `needs_redesign`) while `_normalize_subnode_entries` and parsers accept both plain-English and legacy keys seamlessly. Prompts never ask the model for `has_core` or `in_file`; the deterministic `PlanPlan` writer assigns folder vs. `has_core: false` per `PROTOCOL.md §1`.
3. **Zero Concrete Placeholder Leaks:** Prompt schema blocks use strictly abstract angle-bracket placeholders (e.g., `<helper_name>: "<input -> output contract>"`) rather than concrete illustrative identifier names that a 14B model can copy verbatim into `shared_interfaces`.

## structural_correctness_invariants

1. **Strict Reference-Only Active `RCG` Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):** `M3A` receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`) from `M2`'s `implementation_liaison` (`[0_5_4_1_1]`) pointing to `M1` spec, concept, data, and glossary `@rcg/...` refs. It dereferences those IDs in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) to pull live 48-layer `RCG 2` KV handles, connected neighborhoods, `[0_5_0_3]` 7-signal certainty `4D` KV `attention_gain_v1` weights, and `[0_5_0_2]` propagated `circuit.received_context`. Before returning, `M3A` writes planned classes, functions, `sub_node_of`/`co_node_of`/`depends_on`/`shared_interface` `RCGConnector` edges, merged/pruned structural updates, certainty metadata, and advisory structural diagnoses directly into `RCG 1` and `RCG 2`, then returns strictly `@rcg/...` `node` references via `RCGReferenceEnvelope`.
2. **Single Top-Level Entry Per Required Symbol:** `Pass 1` allocates exactly one top-level component per required function or class in the specification and forbids inventing duplicate top-level wrapper or `*_helper` mirrors alongside an already-declared entry point; internal helper steps belong inside their owning component.
3. **Non-Recursive Branch Expansion & `co-node` Dependency Connector Deduplication:** During `_expand_branch_pass1`, every branch prompt is scoped strictly to that component's own contract. If a proposed `sub_node` shares a name with an already-declared top-level `co-node` or any enclosing `super_node` along its path, the planner deterministically drops the redundant `sub_node` and emits a typed `depends_on` `RCGConnector` edge to the existing node inside `ActiveRCGCircuit` rather than duplicating or renaming it into a composite alias that breaks downstream callers and tests.
4. **Mandatory Complete Callable Signatures:** Every planned function or method must carry a complete, typed, non-empty parameter signature matching its inputs and outputs (rejecting or repairing bare zero-argument placeholders on parameterized helpers before settling).
5. **Enforced Pass-2 Merge Pruning in the Active `RCG`:** When `_pass2_way_down` accepts `merge_groups` collapsing helper sets back into an owning component, it deterministically prunes every superseded nested `sub_node` from both the final node registry and `ActiveRCGCircuit`, re-pointing all surviving `RCGConnector` dependency edges to the merged target node so ghost nested duplicates never survive into `stage_03_m3a_plan.json` or `RCG 1`.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` dispatches from `implementation_liaison` (`[0_5_4_1_1]`) referencing `M1` `@rcg/...` nodes, dereferenced in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` alongside `circuit.received_context` and `attention_gain_v1`.
- **Co-Nodes:** Writes settled structural nodes and `depends_on`/`shared_interface` connectors into `[0_5_0]`, consumed by `m3b_code_building_and_repair` (`[0_5_4_2_1]`), `m3c_test_authoring` (`[0_5_4_2_2]`), `m4_laboratory_verification` (`[0_5_4_3]`), and `m5_final_delivery` (`[0_5_4_4]`).
- **Downstream Dependents:** Produces the live structural RCG DAG executed bottom-up by `orchestrator` (`[0_5_4_5]`).

## design

```yaml
inline:
  _m3a_up_instruction:
    designation: code (function)
    description: "Delegates M3A upward mix_batch instructions to canonical V6 unified_up_instruction with zero summarize wording."
  _m3a_down_instruction:
    designation: code (function)
    description: "Delegates M3A downward mix_batch instructions to canonical B3 unified_down_instruction with Conflict: and E4b clauses."
  _normalize_subnode_entries:
    designation: code (function)
    description: "Normalizes plain-English YAML keys (parts, needs_subparts, description, shared_interfaces, needs_redesign) and legacy aliases."
  M3ATwoPassOntologyPyramid:
    designation: code (class)
    description: "Two-Pass Ontology Pyramid planner and advisory structural failure diagnoser wired into the Central Active RCG Hub."
  _expand_branch_pass1:
    designation: code (method)
    description: "Expands dense branches via scoped sub-pyramids, deduplicating matching co-nodes/super_nodes into typed depends_on RCGConnector edges."
  _pass2_way_down:
    designation: code (method)
    description: "Settles Pass-2 ontology into 20-40-line sub_nodes with complete callable signatures and deterministically prunes merged sub_nodes."
  diagnose_node_failure_pyramid:
    designation: code (method)
    description: "Produces advisory structural failure diagnoses (DIRECT=0.30, separated from Rung 0 M4 witnesses) written to the Active RCG."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (compat: `Research/pyramid_graph_model/m3a_two_pass_ontology_pyramid.py`).
