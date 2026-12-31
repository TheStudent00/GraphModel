---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.ingest_outer_door_input
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: ingest_outer_door_input
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_0_m1_input_analysis/node_0_5_4_0_0_M1InputAnalysisModule/node_0_5_4_0_0_2_ingest_outer_door_input/CORE_0_5_4_0_0_2_ingest_outer_door_input.md
super_node:
    name: M1InputAnalysisModule
    path: ../CORE_0_5_4_0_0_M1InputAnalysisModule.md
sub_nodes: []
---

# CORE 0_5_4_0_0_2 — ingest_outer_door_input

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.ingest_outer_door_input
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M1InputAnalysisModule](../CORE_0_5_4_0_0_M1InputAnalysisModule.md)

## sub_nodes

*(none — leaf node)*

## definition

Entry outer-door method (`analyze` in `lossless_trinity_pyramid.py:1476` + Phase B `ingest_outer_door_input`) that ingests an untruncated external `task_spec`, runs verbatim data isolation and concept/glossary extraction, encodes immediate live `RCG 2` glossary handles via `TwoRCGBridge.register_glossary_term`, executes `LosslessTrinity` digestion with 7-axis certainty annotation, commits all nodes and typed connectors (`sub_node_of`, `co_node_of`, `specifies`, `data_for`) into `ActiveRCGCircuit` (`Write-Before-Send`), and emits strictly a validated `RCGReferenceEnvelope` to `M2`.

## signature_and_data_shapes

```python
def ingest_outer_door_input(
    self,
    task_spec: str,
    backend: Any,
    bridge: TwoRCGBridge,
    prior_rcg_context: str = "",
    force_recompute: bool = False,
    logistics_bus: Any = None,
    write_rcg1: bool = True,
) -> Dict[str, Any]:
    ...
```

- **Compat Alias (`analyze`):** Accepts the legacy prior-context keyword alias alongside `prior_rcg_context` and returns the result dict containing `"cache_hit"`, `"scan"`, `"apex_handle"`, `"leaf_handles"`, `"core_results"`, `"overview"`, `"concept_nodes"`, `"data_artifacts"`, `"worked_examples_by_symbol"`, `"registered_data_artifacts"`, `"input_certainty"`, `"registered_glossary_terms"`, `"registered_connectors"`, `"rcg1_plan_path"`, and `"handoff_envelope"` (plus compat `"handoff_message"`).
- **Outbound `RCGReferenceEnvelope` Shape:** `sender_module="input_analysis"`, `receiver_module="operations_coordinating"`, `target_ref="@rcg/input_analysis/overview"`, `ref_ids=(*concept_ids, *section_ids, *data_artifact_ids, *glossary_refs)`, `relation="supplies_context"`, `intent="ingest_complete"`, `control_ref=None`.

## rcg_reads_and_writes

- **Reads:** `bridge.scan_input_glossary_and_rcg_matches(task_spec, backend=backend)` (`<1 ms` front-door lookup) and `self._replay_cache` (verifying live `apex_handle.latent_id` in `backend`).
- **Writes (Strict Write-Before-Send):**
  1. `bridge.register_glossary_term(term, defn, backend=backend, scope_node_id="@rcg/global", source_node_id="@rcg/input_analysis")` for every lexically pure glossary pair (live `RCG 2` handle encoded immediately).
  2. `bridge.register_data_artifact(art, backend=backend)` for every `@rcg/input_analysis/data/<slug>` node.
  3. `bridge.translate_node_to_rcg2(spec, backend)` for `@rcg/input_analysis/apex` (level 0), `@rcg/input_analysis/overview` (level 1), every `@rcg/input_analysis/concept/<slug>` (level 2), and every `@rcg/input_analysis/section_<i>` (level 2).
  4. `bridge.connector_registry.bind(...)` + `bridge.circuit.add_edge(...)` for `sub_node_of`, `co_node_of`, `specifies`, `data_for` (linking `@rcg/input_analysis/data/<slug>` -> implicated concept/overview nodes), `guards_reachability_of`, and `defines_to_uses_var`, followed by `bridge.persist_connector_registry()` and optional `bridge.write_rcg1_planplan_tree(...)`.

## algorithm_and_branching

1. **Lexical Purity & Replay Gate:** Call `rcg_ee.assert_lexical_purity(task_spec, context_label="M1InputAnalysisModule.task_spec")`. Compute `spec_sha = sha256(task_spec)` and `cfg_sha = sha256(section_size|local_depth|pyramid_basis|prior_rcg_context)`. When `not force_recompute` and `(model_id, session_epoch, spec_sha, cfg_sha)` hits `_replay_cache` with a live `apex_handle.latent_id`, return `{**cached, "cache_hit": True}`.
2. **Deterministic Extraction & Immediate `RCG 2` Registration:** Call `extract_overview_concepts_and_glossary(task_spec)`. Register every lexically pure `(term, defn)` via `bridge.register_glossary_term(..., backend=backend)` and every `data_artifact` via `bridge.register_data_artifact(art, backend=backend)`.
3. **Front-Door Scan & `LosslessTrinity` Digestion:** Run `bridge.scan_input_glossary_and_rcg_matches(task_spec, backend=backend)` and `self.trinity.step(cleaned_rules_text_or_spec, backend, state_text=..., context_text=..., prior_latent_ids=scan["latent_ids"], bridge=bridge)` over untruncated sections.
4. **7-Axis Mechanical Certainty & `RCG 1`/`RCG 2` Sync:** Score `@rcg/input_analysis/overview`, each concept node, and each `svc_res.sections[i]` via `evaluate_multi_axis_input_certainty(...)`. Construct `PlanPlanNodeSpec` records (`apex_spec`, `overview_spec`, `concept_specs`, `section_specs`), translate each to `RCG 2`, bind `sub_node_of`, `co_node_of`, `specifies`, and `data_for` edges, and persist `.rcg_connectors.json` (plus `RCG 1` tree if `write_rcg1=True`).
5. **Reference-Only `M2` Handoff:** If `logistics_bus is not None`, construct `env = build_reference_envelope(sender_module="input_analysis", receiver_module="operations_coordinating", target_ref="@rcg/input_analysis/overview", ref_ids=(*concept_ids, *section_ids, *data_artifact_ids), relation="supplies_context", intent="ingest_complete", bridge=bridge, verify_registered=True)`, assert `assert_reference_only_envelope(env, bridge=bridge, verify_registered=True)`, and dispatch via `logistics_bus.route_logistics_envelope(env, bridge=bridge, urgency_llm=0.85)` — NEVER embedding raw prose, fixture dicts, or `plain_summary` inside the envelope.

## edge_cases_and_invariants

- **Outer-Door Isolation:** `task_spec` raw text enters ONLY `ingest_outer_door_input`; after Write-Before-Send, zero raw specification strings or fixture payloads cross `M1 -> M2`.
- **Lexical Purity Hard Stop:** Any socio-familial or task-leak token inside `task_spec` raises `ValueError` from `rcg_ee.assert_lexical_purity` before any `RCG 2` encoding or bus dispatch occurs.
- **No Truncation on Long Specs:** All `len(svc_res.sections)` sections are encoded and registered regardless of specification character length (`> 2,500` chars).

## design

```yaml
inputs:
  - name: self
    type: M1InputAnalysisModule
    description: "Bound M1 module instance holding LosslessTrinity and _replay_cache."
  - name: task_spec
    type: str
    description: "Full untruncated external task specification entering the outer door."
  - name: backend
    type: Any
    description: "48-layer latent backend supplying encode_batch/mix_batch and handle residency."
  - name: bridge
    type: TwoRCGBridge
    description: "Central Active RCG bridge coordinating RCG 1 disk archives, RCG 2 KV handles, and ActiveRCGCircuit."
  - name: prior_rcg_context
    type: str
    default: "''"
    description: "Optional prior RCG context string folded into replay config hashing and Trinity stepping."
  - name: force_recompute
    type: bool
    default: "False"
    description: "Bypasses _replay_cache when True to re-encode all nodes and connectors."
  - name: logistics_bus
    type: Optional[Any]
    default: "None"
    description: "Optional MindLogisticsBus receiving the validated M1 -> M2 RCGReferenceEnvelope."
  - name: write_rcg1
    type: bool
    default: "True"
    description: "When True, materializes RCG 1 PlanPlan markdown archive via write_rcg1_planplan_tree."
outputs:
  name: m1_analysis_result
  type: Dict[str, Any]
  description: "Ingestion outcome containing apex/leaf handles, registered RCG URIs, certainty profile, connectors, and validated handoff_envelope."
raises:
  - type: ValueError
    description: "Raised by assert_lexical_purity when task_spec violates PlanPlan lexical canon."
  - type: ReferenceOnlyViolationError
    description: "Raised if the outbound M1 -> M2 envelope references unregistered @rcg/... URIs or leaks raw payload fields."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
    name: build_reference_envelope
    contract: "Builds the strictly reference-only M1 -> M2 envelope after Write-Before-Send completes."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Verifies target_ref, ref_ids, and absence of raw payload fields prior to MindLogisticsBus routing."
```

Phase B target: `Research/pyramid_graph_model/mind/m1_input_analysis.py` (`M1InputAnalysisModule.ingest_outer_door_input`; compat `analyze`).
