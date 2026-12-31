---
id: graph_model.pyramid_unified_five_module_mind.m3a_two_pass_ontology_pyramid
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m3a_two_pass_ontology_pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_m3a_two_pass_ontology_pyramid/CORE_0_5_2_m3a_two_pass_ontology_pyramid.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: _m3a_up_instruction
      designation: code (function)
      in_file: true
    - name: _m3a_down_instruction
      designation: code (function)
      in_file: true
    - name: _normalize_subnode_entries
      designation: code (function)
      in_file: true
    - name: M3ATwoPassOntologyPyramid
      designation: code (class)
      in_file: true
    - name: _expand_branch_pass1
      designation: code (method)
      in_file: true
    - name: _pass2_way_down
      designation: code (method)
      in_file: true
    - name: diagnose_node_failure_pyramid
      designation: code (method)
      in_file: true
---

# CORE 0_5_2 — m3a_two_pass_ontology_pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.m3a_two_pass_ontology_pyramid
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- _m3a_up_instruction — code (function) *(has_core: false)*
- _m3a_down_instruction — code (function) *(has_core: false)*
- _normalize_subnode_entries — code (function) *(has_core: false)*
- M3ATwoPassOntologyPyramid — code (class) *(has_core: false)*
- _expand_branch_pass1 — code (method) *(has_core: false)*
- _pass2_way_down — code (method) *(has_core: false)*
- diagnose_node_failure_pyramid — code (method) *(has_core: false)*

## definition

Two-Pass Ontology Pyramid planner and structural failure diagnoser (`Research/pyramid_graph_model/m3a_two_pass_ontology_pyramid.py`). Replaces ad-hoc external DFS planning with a two-pass neural Pyramid: `Pass 1` seeds top-level components from `M1` section handles and expands dense branches through scoped local sub-pyramids, while `Pass 2` performs side-by-side upward re-clustering and downward settling into cohesive `20`–`40`-line `sub_nodes` with aligned `co-node` contracts ready for deterministic `RCG 1` PlanPlan emission and bottom-up wave synthesis.

## prompt_and_lexical_invariants

1. **Canonical `V6` / `B3` / `E4b` Mix Instructions:** Every `mix_batch` operation inside `M3A` (Pass-1 apex down, seed bind, dense sub-pyramid up/down, Pass-2 re-cluster up, cleanup apex, settle down, diagnosis, and resplit sub-pyramid) routes through `_m3a_up_instruction` and `_m3a_down_instruction`, which delegate directly to `unified_up_instruction` / `unified_down_instruction` in `lossless_trinity_pyramid` (`[0_5_0]`). Zero `"summary"` / `"summarize"` / `"summaries"` wording appears anywhere.
2. **Pure Plain-English LLM Prompts & Backward-Compatible Parsing:** All system and user prompts (`_PASS1_BOUNDARY_SYS`, `_PASS2_SETTLE_SYS`, `_DIAG_SYS`, root/branch/repair/settle/diagnosis/resplit prompts) strip `100%` of internal PlanPlan and pipeline jargon (`sub_nodes`, `in_file`, `is_dense`, `co_node_contracts`, `Phase-4`, `Pass-2`, `super_node`, `co-node`). Prompts use lean plain-English YAML keys (`parts`, `needs_subparts`, `description`, `shared_interfaces`, `needs_redesign`) while `_normalize_subnode_entries` and parsers accept both plain-English and legacy keys seamlessly. Prompts never ask the model for `in_file: false`; the deterministic PlanPlan writer assigns folder vs. `in_file: true` per `PROTOCOL.md §1`.
3. **Zero Concrete Placeholder Leaks:** Prompt schema blocks use strictly abstract angle-bracket placeholders (e.g., `<helper_name>: "<input -> output contract>"`) rather than concrete illustrative identifier names that a 14B model can copy verbatim into `shared_interfaces`.

## structural_correctness_invariants

1. **Strict Reference-Only Active RCG Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):** `M3A` receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`; carrying `sender_ref`/`sender_module`, `receiver_ref`/`receiver_module`, `target_ref`, `ref_ids`, `relation`/`intent`, and optional `control_ref` — never raw copied prose, code/test strings, failure tracebacks, or ad-hoc side-channel payload dicts) from `M2`'s `code_implementation_liaison` pointing to `M1` spec, concept, data, and glossary `@rcg/...` refs. It dereferences those IDs in `O(1)` in memory via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_1]`) to pull live 48-layer `RCG 2` KV handles, connected neighborhoods, `[0_5_6]` 7-signal certainty `4D` KV `attention_gain_v1` weights, and `[0_5_9]` propagated `circuit.received_context`. Before returning, `M3A` writes planned classes, functions, `sub_node_of`/`co_node_of`/`depends_on`/`shared_interface` `RCGConnector` edges, merged/pruned structural updates, certainty metadata, and structural diagnoses directly into `RCG 1` and `RCG 2` inside the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`), then returns strictly `@rcg/...` `node` references via `RCGReferenceEnvelope`.
2. **Single Top-Level Entry Per Required Symbol:** `Pass 1` allocates exactly one top-level component per required function or class in the specification and forbids inventing duplicate top-level wrapper or `*_helper` mirrors alongside an already-declared entry point; internal helper steps belong inside their owning component.
3. **Non-Recursive Branch Expansion & `co-node` Dependency Connector Deduplication:** During `_expand_branch_pass1`, every branch prompt is scoped strictly to that component's own contract. If a proposed `sub_node` shares a name with an already-declared top-level `co-node` or any enclosing `super_node` along its path, the planner deterministically drops the redundant `sub_node` and emits a typed `depends_on` `RCGConnector` edge to the existing node inside `ActiveRCGCircuit` rather than duplicating or renaming it into a composite alias that breaks downstream callers and tests.
4. **Mandatory Complete Callable Signatures:** Every planned function or method must carry a complete, typed, non-empty parameter signature matching its inputs and outputs (rejecting or repairing bare zero-argument placeholders on parameterized helpers before settling).
5. **Enforced Pass-2 Merge Pruning in the Active RCG:** When `_pass2_way_down` accepts `merge_groups` collapsing helper sets back into an owning component, it deterministically prunes every superseded nested `sub_node` from both the final node registry and `ActiveRCGCircuit`, re-pointing all surviving `RCGConnector` dependency edges to the merged target node so ghost nested duplicates never survive into `stage_03_m3a_plan.json` or `RCG 1`.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` dispatches from `M2` `code_implementation_liaison` (`[0_5_0]` `lossless_trinity_pyramid`) referencing `M1` spec/concept/data/glossary `@rcg/...` `node`s and latent handles, dereferenced in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` alongside `ActiveRCGCircuit`, propagated `circuit.received_context`, and `[0_5_6]` 7-signal certainty `4D` KV `attention_gain_v1` weights from the **Central Active RCG Hub** (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`).
- **Co-Nodes:** Writes settled structural `node`s, typed `depends_on`/`shared_interface` connectors, and aligned `co-node` contracts directly into the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`) before returning strictly `@rcg/...` `RCGReferenceEnvelope`s, consumed by `m3b_todo_depth_pyramid` (`[0_5_3]`), `m3c_test_author_pyramid` (`[0_5_4]`), `per_node_lab_verifier` (`[0_5_5]`), and `m5_delivery_and_logistics` (`[0_5_7]`, `planplan_rcg1_compiler`).
- **Downstream Dependents:** Produces the live structural RCG DAG executed bottom-up by `five_module_pyramid_mind` (`[0_5_8]`) and writes advisory structural failure diagnoses (`diagnose_node_failure_pyramid`, kept strictly separate from sacred `Rung 0` `M4` witnesses) into the Active RCG prior to returning `@rcg/...` references.

## design

```yaml
inline:
  _m3a_up_instruction:
    description: _m3a_up_instruction (code (function)) defined inside m3a_two_pass_ontology_pyramid.
  _m3a_down_instruction:
    description: _m3a_down_instruction (code (function)) defined inside m3a_two_pass_ontology_pyramid.
  _normalize_subnode_entries:
    description: _normalize_subnode_entries (code (function)) defined inside m3a_two_pass_ontology_pyramid.
  M3ATwoPassOntologyPyramid:
    description: M3ATwoPassOntologyPyramid (code (class)) defined inside m3a_two_pass_ontology_pyramid.
  _expand_branch_pass1:
    description: _expand_branch_pass1 (code (method)) defined inside m3a_two_pass_ontology_pyramid.
  _pass2_way_down:
    description: _pass2_way_down (code (method)) defined inside m3a_two_pass_ontology_pyramid.
  diagnose_node_failure_pyramid:
    description: diagnose_node_failure_pyramid (code (method)) defined inside m3a_two_pass_ontology_pyramid.
```
