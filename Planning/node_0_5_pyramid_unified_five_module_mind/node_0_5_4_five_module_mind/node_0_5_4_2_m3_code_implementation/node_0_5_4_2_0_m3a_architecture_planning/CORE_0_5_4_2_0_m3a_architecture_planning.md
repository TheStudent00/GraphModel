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
      path: node_0_5_4_2_0_0__m3a_up_instruction/CORE_0_5_4_2_0_0__m3a_up_instruction.md
    - name: _m3a_down_instruction
      path: node_0_5_4_2_0_1__m3a_down_instruction/CORE_0_5_4_2_0_1__m3a_down_instruction.md
    - name: _normalize_subnode_entries
      path: node_0_5_4_2_0_2__normalize_subnode_entries/CORE_0_5_4_2_0_2__normalize_subnode_entries.md
    - name: M3ATwoPassOntologyPyramid
      path: node_0_5_4_2_0_3_M3ATwoPassOntologyPyramid/CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md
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

- [_m3a_up_instruction](node_0_5_4_2_0_0__m3a_up_instruction/CORE_0_5_4_2_0_0__m3a_up_instruction.md) — Canonical upward `mix_batch` instruction factory for `M3A` (`_m3a_up_instruction`).
- [_m3a_down_instruction](node_0_5_4_2_0_1__m3a_down_instruction/CORE_0_5_4_2_0_1__m3a_down_instruction.md) — Canonical downward `mix_batch` instruction factory for `M3A` (`_m3a_down_instruction`).
- [_normalize_subnode_entries](node_0_5_4_2_0_2__normalize_subnode_entries/CORE_0_5_4_2_0_2__normalize_subnode_entries.md) — Plain-English and legacy YAML normalization, callable-signature validation, and placeholder-leak gate for `M3A` planned component entries (`_normalize_subnode_entries`).
- [M3ATwoPassOntologyPyramid](node_0_5_4_2_0_3_M3ATwoPassOntologyPyramid/CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md) — Primary `M3A` Two-Pass Ontology Pyramid orchestrator class (`M3ATwoPassOntologyPyramid`) replacing blind external DFS decomposition with continuous 48-layer KV Latent-ese planning and advisory structural failure diagnosis.

## definition

`M3A` Two-Pass Ontology Pyramid planner, PlanPlan-node ratifier, and advisory structural failure diagnoser (`Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py`; compat `m3a_two_pass_ontology_pyramid.py`). Replaces ad-hoc external DFS planning with a two-pass neural Pyramid: `Pass 1` seeds top-level components from `M1` section handles and expands dense branches through scoped local sub-pyramids, while `Pass 2` performs side-by-side upward re-clustering and downward settling into cohesive `20`–`40`-line `sub_nodes` with aligned `co-node` contracts ready for deterministic `RCG 1` `PlanPlan` emission, `__init__`-first bottom-up wave synthesis, and in-place `PlanPlan` ratification from `M3B` code references.

## prompt_and_lexical_invariants

1. **Canonical `V6` / `B3` / `E4b` Mix Instructions:** Every `mix_batch` operation inside `M3A` (Pass-1 apex down, seed bind, dense sub-pyramid up/down, Pass-2 re-cluster up, cleanup apex, settle down, diagnosis, and resplit sub-pyramid) routes through `_m3a_up_instruction` and `_m3a_down_instruction`, which delegate directly to `unified_up_instruction` / `unified_down_instruction` in `pyramid` (`[0_5_2_0]`). Zero forbidden condensation verbs or noun forms appear anywhere.
2. **Pure Plain-English LLM Prompts & Folder-Backed `CORE` Emission:** All system and user prompts (`_PASS1_BOUNDARY_SYS`, `_PASS2_SETTLE_SYS`, `_DIAG_SYS`, root/branch/repair/settle/diagnosis/resplit prompts) strip `100%` of internal `PlanPlan` and pipeline jargon (`sub_nodes`, `is_dense`, `co_node_contracts`, `Phase-4`, `Pass-2`, `super_node`, `co-node`). Prompts use lean plain-English YAML keys (`parts`, `needs_subparts`, `description`, `shared_interfaces`, `needs_redesign`) while `_normalize_subnode_entries` and parsers accept both plain-English and legacy keys seamlessly. Prompts never ask the model for folder layout flags; under the active ban, every emitted `PlanPlan` node receives its own dedicated folder-backed `CORE` rather than an unbacked leaf flag.
3. **Zero Concrete Placeholder Leaks:** Prompt schema blocks use strictly abstract angle-bracket placeholders (e.g., `<helper_name>: "<input -> output contract>"`) rather than concrete illustrative identifier names that a 14B model can copy verbatim into `shared_interfaces`.

## structural_correctness_invariants

1. **Strict Reference-Only Active `RCG` Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):** `M3A` receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`) from `M2`'s `implementation_liaison` (`[0_5_4_1_1]`) pointing to `M1` spec, concept, data, and glossary `@rcg/...` refs. It dereferences those IDs in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) to pull live 48-layer `RCG 2` KV handles, connected neighborhoods, `[0_5_0_3]` 7-signal certainty `4D` KV `attention_gain_v1` weights, and `[0_5_0_2]` propagated `circuit.received_context`. Before returning, `M3A` writes planned classes, functions, `sub_node_of`/`co_node_of`/`depends_on`/`shared_interface` `RCGConnector` edges, merged/pruned structural updates, certainty metadata, and advisory structural diagnoses directly into `RCG 1` and `RCG 2`, then returns strictly `@rcg/...` `node` references via `RCGReferenceEnvelope`.
2. **Single Top-Level Entry Per Required Symbol:** `Pass 1` allocates exactly one top-level component per required function or class in the specification and forbids inventing duplicate top-level wrapper or `*_helper` mirrors alongside an already-declared entry point; internal helper steps belong inside their owning component.
3. **Non-Recursive Branch Expansion & `co-node` Dependency Connector Deduplication (Turn-10 Fix):** During `_expand_branch_pass1`, every branch prompt is scoped strictly to that component's own contract. If a proposed `sub_node` matches an existing top-level `co-node` or any enclosing `super_node` along its path, the planner deterministically drops the redundant `sub_node` and emits a typed `depends_on` `RCGConnector` edge to the existing node inside `ActiveRCGCircuit` rather than duplicating or composite-renaming it.
4. **Mandatory Complete Callable Signatures:** Every planned function or method must carry a complete, typed, non-empty parameter signature matching its inputs and outputs (rejecting or repairing bare zero-argument placeholders on parameterized helpers before settling).
5. **Enforced Pass-2 Merge Pruning in the Active `RCG`:** When `_pass2_way_down` accepts `merge_groups` collapsing helper sets back into an owning component, it deterministically prunes every superseded nested `sub_node` from both the final node registry and `ActiveRCGCircuit`, re-pointing all surviving `depends_on` `RCGConnector` edges to the merged target node.
6. **In-Place `PlanPlan`-Node Ratification (`ratify_plan_node_from_code_ref`):** After `M3B` builds a node and sends a strict `RCGReferenceEnvelope` carrying `@rcg/code/node/<slug>` and `@rcg/plan/<nid>`, `M3A` dereferences `@rcg/code/node/<slug>` via AST inspection, preserves any explicitly prompt-locked signature (`prompt_locked_signature`), and otherwise updates the `PlanPlan` node (`@rcg/plan/<nid>`) in place in the Active `RCG` with `M3B`'s chosen calling form (`calling_form`, `ratified_symbol`, `oop_owner_class`, `oop_method_name`, `init_signature`, `init_params`, `self_fields`, `method_signatures`, `return_shape`, `ratified_from_m3b=True`).
7. **`__init__`-First Class Wave Ordering (`compute_bottom_up_waves`):** `compute_bottom_up_waves` schedules any class `__init__` node ahead of instance methods on the same `oop_owner_class` so constructors are synthesized and ratified before dependent methods and test harnesses.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` dispatches from `implementation_liaison` (`[0_5_4_1_1]`) referencing `M1` `@rcg/...` nodes, plus inbound `@rcg/code/node/<slug>` + `@rcg/plan/<nid>` ratification envelopes from `M3B` (`[0_5_4_2_1]`), dereferenced in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` alongside `circuit.received_context` and `attention_gain_v1`.
- **Co-Nodes:** Writes settled and `M3B`-ratified `@rcg/plan/<nid>` structural nodes and `depends_on`/`shared_interface` connectors into `[0_5_0]`, consumed by `m3b_code_building_and_repair` (`[0_5_4_2_1]`), `m3c_test_authoring` (`[0_5_4_2_2]`), `m4_laboratory_verification` (`[0_5_4_3]`), and `m5_final_delivery` (`[0_5_4_4]`).
- **Downstream Dependents:** Produces the live structural `Reflective Call Graph` DAG executed bottom-up by `orchestrator` (`[0_5_4_5]`).

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid
    name: pyramid
    contract: "Supplies canonical V6 unified_up_instruction and B3 unified_down_instruction templates."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair
    name: m3b_code_building_and_repair
    contract: "Consumes settled RCG ontology refs, executes bottom-up waves, and returns @rcg/code/node/<slug> + @rcg/plan/<nid> envelopes for M3A ratification."
sub_nodes:
  - _m3a_up_instruction
  - _m3a_down_instruction
  - _normalize_subnode_entries
  - M3ATwoPassOntologyPyramid
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (compat: `Research/pyramid_graph_model/m3a_two_pass_ontology_pyramid.py`).
