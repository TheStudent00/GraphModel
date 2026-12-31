---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m3c_test_authoring
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_2_m3c_test_authoring/CORE_0_5_4_2_2_m3c_test_authoring.md
super_node:
    name: m3_code_implementation
    path: ../CORE_0_5_4_2_m3_code_implementation.md
sub_nodes:
    - name: M3CTestAuthorPyramid
      path: node_0_5_4_2_2_0_M3CTestAuthorPyramid/CORE_0_5_4_2_2_0_M3CTestAuthorPyramid.md
    - name: build_emit_prompt
      path: node_0_5_4_2_2_1_build_emit_prompt/CORE_0_5_4_2_2_1_build_emit_prompt.md
    - name: validate_emitted_io_cases
      path: node_0_5_4_2_2_2_validate_emitted_io_cases/CORE_0_5_4_2_2_2_validate_emitted_io_cases.md
---

# CORE 0_5_4_2_2 — m3c_test_authoring

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3_code_implementation](../CORE_0_5_4_2_m3_code_implementation.md)

## sub_nodes

- [M3CTestAuthorPyramid](node_0_5_4_2_2_0_M3CTestAuthorPyramid/CORE_0_5_4_2_2_0_M3CTestAuthorPyramid.md) — Stateful `M3C` test authoring engine coordinating `LosslessTrinity` State and Context cores (`[0_5_2_2]`), deterministic AST test validation (`validate_emitted_io_cases`), Hub-backed `ActiveRCGCircuit` queries, and reference-only `RCGReferenceEnvelope` replies.
- [build_emit_prompt](node_0_5_4_2_2_1_build_emit_prompt/CORE_0_5_4_2_2_1_build_emit_prompt.md) — Constructs canonical plain-English `M3C` test-authoring prompts adhering to `V6`/`B3`/`E4b` purity: serializes target and `co-node` metadata with `description` payload keys (never raw internal jargon), attaches scoped section focus, worked examples, and forbidden-symbol isolation lists, and enforces `0` prohibited lossy-condensation directives or internal PlanPlan jargon.
- [validate_emitted_io_cases](node_0_5_4_2_2_2_validate_emitted_io_cases/CORE_0_5_4_2_2_2_validate_emitted_io_cases.md) — Validates synthesized `M3C` `IO_CASES` and `def test_*():` suites for AST/syntactic soundness, truncated-block salvageability, non-duplication diversity (`uniq_n / raw_n >= 0.6`), boundary and exception-class coverage, forbidden-symbol isolation, and exact specification token, identifier, and grammar fidelity.

## definition

Node-scoped `M3C` Test Authoring Pyramid (`Research/pyramid_graph_model/mind/m3/m3c_test_authoring.py`; compat `m3c_test_author_pyramid.py`). Wired directly into `[0_5_0]` under the strict `RCGReferenceEnvelope` contract: dereferences `M3A`-ratified `@rcg/plan/<nid>` and `implementation_liaison` `@rcg/...` refs via `TwoRCGBridge.dereference_rcg_refs`, queries `ActiveRCGCircuit` directly (zero raw-dict bypass) without feeding `M3B`'s raw logic body into test generation, authors executable behavioral `IO_CASES` / `def test_*():` (with explicit owning-class instantiation for ratified stateful class methods) strictly from connected spec rules, ratified `PlanPlan` interfaces, `co-node` connectors, and isolated `M1` verbatim data nodes, writes `IO_CASES` and `CONFLICT_FLAGGED_M3B_VS_M3C` conflict nodes/edges into the Active `RCG` first, and returns strictly `@rcg/...` refs with zero held-out test leakage.

## contracts_and_invariants

1. **Strict Reference-Only Active `RCG` Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):**
   - Receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`) carrying `M3A`'s updated `@rcg/plan/<nid>` alongside `implementation_liaison` (`[0_5_4_1_1]`) `@rcg/...` spec, `M1` isolated verbatim data (`@rcg/input_analysis/data/*`), and `co-node` refs; dereferences in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) and queries `ActiveRCGCircuit` directly (`[0_5_0_2]` + `[0_5_0_3]`) to pull live 48-layer `RCG 2` handles, `attention_gain_v1` weights, ratified interface metadata (`calling_form`, `ratified_symbol`, `oop_owner_class`, `oop_method_name`, `init_signature`, `init_params`, `self_fields`, `method_signatures`, `return_shape`), `co-node` connectors, and propagated `circuit.received_context`. Never feeds `M3B`'s raw logic body into test-generation prompts, preserving independent behavioral testing.
   - Before returning, writes authored behavioral `IO_CASES` nodes — plus any explicit typed `CONFLICT_FLAGGED_M3B_VS_M3C` conflict node and `m3b_vs_m3c_conflict` `RCGConnector` edge via `[0_5_0_4]` when `M3B`'s code and `M3C`'s expectations disagree without an authoritative `M1` worked example or `Rung 0` witness (never silently deleting failing tests to force a green status) — directly into `[0_5_0]`, then returns strictly `@rcg/...` references via `RCGReferenceEnvelope`.
2. **Node-Scoped Specification Grounding:** Provides each individual node strictly its own logical specification handle(s) plus the global `M1` apex, `1`-hop `co-node` interface connectors, and matching isolated `M1` verbatim data `sub_node`s pulled from `ActiveRCGCircuit` — reserving multi-section `UP -> DOWN` pyramids for genuine multi-section nodes to eliminate redundant whole-spec fan-out.
3. **Behavioral Coverage & Explicit Owning-Class Instantiation:** Authors concrete behavioral `IO_CASES` for top-level entrypoints AND behavioral helper `sub_node`s (component methods and standalone helper functions, excluding pure exception classes per `[0_5_3_2]`) so broken helper logic cannot pass silently on syntax-only gates. Whenever the ratified `PlanPlan` node declares a stateful/owning class method, `M3C` supports explicit owning-class instantiation (`owner_class` + `init_args`/`init_kwargs` in `IO_CASES` or `OwnerClass(...)` inside `def test_*():`) instead of forcing bare function calls.
4. **Canonical `V6`/`B3`/`E4b` Prompt Purity & Exact Spec Fidelity:** All `M3C` `UP`/`DOWN` mix ops derive from canonical `V6`/`B3` + `Conflict:` / `PRIOR NOTES & DEFINITIONS` anti-overwrite wording (zero lossy-condensation directives, `0` internal jargon; prompt JSON payloads use `description`). Emitted `IO_CASES` respect exact specification lexical, grammar, compound-identifier, operator, boundary, and exception-class rules rather than dropping parts of inputs or inventing unsupported expectations.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` dispatches from `M3A` (updated `@rcg/plan/<nid>`) and `implementation_liaison` (`[0_5_4_1_1]`), dereferenced via `[0_5_0_0]` + direct `ActiveRCGCircuit` queries (`[0_5_0_2]`) + `[0_5_0_3]` certainty.
- **Co-Nodes:** Records `CONFLICT_FLAGGED_M3B_VS_M3C` via `belief_revision` (`[0_5_0_4]`) against `m3b_code_building_and_repair` (`[0_5_4_2_1]`).
- **Downstream Dependents:** Feeds deterministic `M4` execution (`[0_5_4_3]` / `[0_5_3_0]`) strictly via `@rcg/...` references.

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Direct ActiveRCGCircuit queries for co-node connectors, attention_gain_v1, and received_context."
    description: "Supplies live structural context without raw-dict bypass."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
    name: dereference_and_validation
    contract: "assert_reference_only_envelope / dereference_envelope_bundle"
    description: "Enforces strict @rcg/... reference-only inbound and outbound handoffs."
sub_nodes:
  - M3CTestAuthorPyramid
  - build_emit_prompt
  - validate_emitted_io_cases
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3c_test_authoring.py` (compat: `Research/pyramid_graph_model/m3c_test_author_pyramid.py`).
