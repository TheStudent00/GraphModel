---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.author_node_io_cases
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: author_node_io_cases
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_2_m3c_test_authoring/node_0_5_4_2_2_0_M3CTestAuthorPyramid/node_0_5_4_2_2_0_0_author_node_io_cases/CORE_0_5_4_2_2_0_0_author_node_io_cases.md
super_node:
    name: M3CTestAuthorPyramid
    path: ../CORE_0_5_4_2_2_0_M3CTestAuthorPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_2_0_0 — author_node_io_cases

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.author_node_io_cases
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M3CTestAuthorPyramid](../CORE_0_5_4_2_2_0_M3CTestAuthorPyramid.md)

## sub_nodes

*(none yet)*

## definition

Dereferences an inbound `RCGReferenceEnvelope` carrying `M3A`'s updated `@rcg/plan/<nid>`, queries `ActiveRCGCircuit` directly (zero raw-dict bypass) for specification rules, ratified `PlanPlan` interface metadata, `co-node` interface connectors, `M1` `@rcg/input_analysis/data/*` artifacts, and propagated `circuit.received_context` (without feeding `M3B`'s raw logic body into test generation, preserving independent behavioral testing), authors executable behavioral `IO_CASES` / `def test_*():` for top-level entrypoints and behavioral helper `sub_node`s (using explicit owning-class instantiation via `owner_class` + `init_args`/`init_kwargs` or `OwnerClass(...)` whenever the ratified `PlanPlan` node declares a stateful/owning class method, and excluding pure exception classes), commits authored suites and explicit `CONFLICT_FLAGGED_M3B_VS_M3C` conflict nodes plus `m3b_vs_m3c_conflict` connectors to `[0_5_0]`, and returns strictly `@rcg/...` references via `RCGReferenceEnvelope`.

## signature_and_data_shapes

```python
def author_node_io_cases(
    self,
    envelope: RCGReferenceEnvelope,
    *,
    bridge: TwoRCGBridge,
    backend: Any = None,
    force_regenerate: bool = False,
) -> RCGReferenceEnvelope: ...
```

- **Inbound `envelope`:** Validated `RCGReferenceEnvelope` (`relation="requests_test_authoring"`, `intent="author_tests"`) carrying `M3A`'s ratified `@rcg/plan/<nid>` (plus optional `@rcg/code/node/<id>` strictly for downstream conflict recording, never fed as raw logic body into test generation), supporting `@rcg/input_analysis/data/*` and `co-node` URIs in `ref_ids`, and optional ETA-scrubbed `control_ref`.
- **Dereferenced Hub Slice:** `DereferencedEnvelopeBundle` containing `target_record` (node kind, signature, `oop_role`, `latent_id`, and ratified `PlanPlan` fields: `calling_form`, `ratified_symbol`, `oop_owner_class`, `oop_method_name`, `init_signature`, `init_params`, `self_fields`, `method_signatures`, `return_shape`, `ratified_from_m3b`), `neighborhood_edges` (`1`-hop `RCGConnector` bindings), `propagated_context` (`ActiveRCGCircuit.received_context`), and `attention_gains` (`4D` KV log-gains from `[0_5_0_3]`).
- **Outbound `RCGReferenceEnvelope`:** Points `target_ref` to the persisted `@rcg/tests/<node_slug>` artifact and includes any newly committed `@rcg/conflict/<node_slug>/*` URIs in `ref_ids` (`relation="supplies_context"`, `intent="author_tests"`).

## rcg_reads_and_writes

- **Reads:** Calls `assert_reference_only_envelope(envelope, bridge=bridge)` (`[0_5_1_1_0]`) and resolves all `@rcg/...` URIs in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`). Queries `bridge.circuit` (`ActiveRCGCircuit`, `[0_5_0_2]`) directly for `WarmHeader` certainty, `received_context`, ratified `@rcg/plan/<nid>` interface fields, `1`-hop `co-node` contracts, and `@rcg/input_analysis/data/*` worked examples without reading raw off-hub dictionaries or feeding `M3B`'s raw logic body into test-generation prompts.
- **Writes:** Before constructing the return envelope (`Write-Before-Send`), writes the validated `IO_CASES` module into `@rcg/tests/<node_slug>` (`TwoRCGBridge.vault` + `circuit.register_node`), links `specifies` / `tests_node` connectors in `RCGConnectorRegistry` (`[0_5_0_1]`), and—whenever `M3B` candidate outputs disagree with `M3C` expectations absent an authoritative `M1` worked example or `Rung 0` witness—commits a typed `CONFLICT_FLAGGED_M3B_VS_M3C` node plus a `m3b_vs_m3c_conflict` `RCGConnector` edge via `[0_5_0_4]`.

## algorithm_and_branching

1. Validate inbound `envelope` via `assert_reference_only_envelope` and dereference `envelope.all_refs()` via `bridge.dereference_rcg_refs`.
2. Inspect `target_record` metadata: if the target is a pure exception class (`is_exception_node`) or structural component class (`is_component_class_node`), write a `skipped_structural_node` marker ref in `[0_5_0]` and return immediately. If `is_internal_helper_node` is true and the node is neither a behavioral `oop_role == "method"` nor backed by `@rcg/input_analysis/data/*` examples, check `allow_helper_synthesis` before skipping or authoring.
3. Compute the deterministic SHA-256[:24] cache key over target signature, `co-node` names, worked-example digest, scoped latent IDs, and forbidden unbuilt symbols; on cache hit (and `not force_regenerate`), ensure the Hub node ref is registered and return its `RCGReferenceEnvelope`.
4. If `backend` is `None` or lacks `generate`, deterministically convert any dereferenced `@rcg/input_analysis/data/*` worked examples into `IO_CASES` via `_worked_examples_to_io_cases`; otherwise invoke `build_scoped_spec_pyramid` (`[0_5_4_2_2_0_1]`) to obtain scoped leaf latent handles and section hints.
5. For each scoped slice, render the prompt via `build_emit_prompt` (`[0_5_4_2_2_1]`) using only the ratified `@rcg/plan/<nid>` interface (never `M3B`'s raw logic body) — instructing explicit owning-class instantiation (`owner_class` + `init_args`/`init_kwargs` in `IO_CASES` or `OwnerClass(...)` inside `def test_*():`) whenever the ratified `PlanPlan` node declares a stateful/owning class method instead of forcing bare function calls — attach `<1 ms` front-door glossary context (`_apply_front_door`), call `backend.generate(system=_EMIT_SYSTEM, latent_ids=..., temperature=0.0)`, and validate/repair syntax, deduplication, and spec fidelity via `validate_emitted_io_cases` (`[0_5_4_2_2_2]`), retrying up to `self.max_retries` times with `_RETRY_DUPLICATE_NOTE` or `_RETRY_SYNTAX_NOTE`.
6. Combine slice suites via `_combine_test_slices`, detect any non-crashing `M3B`-vs-`M3C` value mismatches against dereferenced candidate artifacts, persist `@rcg/tests/<node_slug>` and any `CONFLICT_FLAGGED_M3B_VS_M3C` + `m3b_vs_m3c_conflict` edges into `[0_5_0]`, and return the validated outbound `RCGReferenceEnvelope`.

## edge_cases_and_invariants

- **Independent Behavioral Testing (`M3B` Body Isolation):** `M3B`'s raw logic body is NEVER fed into `M3C` test-generation prompts; authoring reads solely specification rules, `M1` data nodes, `co-node` contracts, and `M3A`'s ratified `@rcg/plan/<nid>` interface.
- **Stateful Owning-Class Instantiation:** Whenever the ratified `PlanPlan` node declares a stateful/owning class method, emitted suites support `owner_class` + `init_args`/`init_kwargs` in `IO_CASES` or `OwnerClass(...)` inside `def test_*():` rather than forcing bare function calls.
- **Zero Raw-Dict Bypass:** `author_node_io_cases` MUST NEVER accept or forward raw specification dumps or off-hub dicts across module boundaries; every read originates from `bridge.dereference_rcg_refs` and `ActiveRCGCircuit`.
- **Conflict Non-Suppression:** Failing `M3C` assertions that conflict with `M3B` behavior are NEVER silently deleted to force a green status; they are preserved verbatim as `CONFLICT_FLAGGED_M3B_VS_M3C` nodes linked by `m3b_vs_m3c_conflict` edges.
- **Exception & Helper Separation:** Pure exception definitions never receive `IO_CASES` synthesis requests, whereas behavioral helper `sub_node`s with non-empty signatures receive concrete behavioral test cases.
- **Zero Held-Out Leakage:** Authoring consumes solely task specification handles, `M1` data nodes, and `co-node` contracts — never held-out grading suites.

## design

```yaml
inputs:
  - name: self
    type: M3CTestAuthorPyramid
    description: "M3C test authoring engine instance."
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Inbound reference-only envelope from implementation_liaison targeting a callable node."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Central Active RCG hub bridge used for O(1) dereference and Write-Before-Send commits."
  - name: backend
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Latent 48-layer generation backend (or None for deterministic worked-example fallback)."
  - name: force_regenerate
    type: bool
    default: "False"
    kw_only: true
    description: "When True, bypasses _test_cache and re-authors IO_CASES from live circuit handles."
outputs:
  name: tests_envelope
  type: RCGReferenceEnvelope
  description: "Validated reference-only envelope pointing to @rcg/tests/<node_slug> and any conflict refs in [0_5_0]."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if the inbound or outbound envelope violates strict @rcg/... reference-only rules."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.build_scoped_spec_pyramid
    name: build_scoped_spec_pyramid
    contract: "Supplies node-scoped latent handles and multi-section UP/DOWN leaves."
    description: "Eliminates redundant whole-spec fan-out for single-section nodes."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.build_emit_prompt
    name: build_emit_prompt
    contract: "Formats canonical V6/B3/E4b plain-English test emission prompts."
    description: "Feeds prompt text to backend.generate with zero prohibited jargon."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.validate_emitted_io_cases
    name: validate_emitted_io_cases
    contract: "Validates AST syntax, deduplication, and spec token fidelity."
    description: "Filters or triggers retries on malformed or duplicated IO_CASES."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3c_test_authoring.py` (`M3CTestAuthorPyramid.author_node_io_cases`; compat `author_tests_for_node`).
