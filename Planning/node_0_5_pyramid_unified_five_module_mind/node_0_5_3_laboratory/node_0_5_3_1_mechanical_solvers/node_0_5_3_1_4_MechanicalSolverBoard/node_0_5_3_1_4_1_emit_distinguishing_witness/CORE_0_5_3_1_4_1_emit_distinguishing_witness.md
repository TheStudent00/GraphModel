---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.emit_distinguishing_witness
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: emit_distinguishing_witness
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_1_mechanical_solvers/node_0_5_3_1_4_MechanicalSolverBoard/node_0_5_3_1_4_1_emit_distinguishing_witness/CORE_0_5_3_1_4_1_emit_distinguishing_witness.md
super_node:
    name: MechanicalSolverBoard
    path: ../CORE_0_5_3_1_4_MechanicalSolverBoard.md
sub_nodes: []
---

# CORE 0_5_3_1_4_1 — emit_distinguishing_witness

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.emit_distinguishing_witness
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [MechanicalSolverBoard](../CORE_0_5_3_1_4_MechanicalSolverBoard.md)

## sub_nodes

*(none yet)*

## definition

Runs zero-LLM boundary and differential probing (`AutoDataSynthesizer`, `probe_callable_against_witnesses`, `verify_code_on_witness_pool`), commits structured `WITNESS_TABLE_JSON:` witnesses as sacred `Rung 0` `@rcg/lab/witness/<node_id>/<sha>` nodes with `evidence_for` edges, and returns strictly `@rcg/...` references.

## rcg_reads_and_writes

- **Reads:** Dereferences target node contracts, `M1` `@rcg/input_analysis/data/*` worked-example nodes, `M3C` `IO_CASES`, and candidate or reference callables from `TwoRCGBridge` (`[0_5_0_0]`) and `ActiveRCGCircuit` (`[0_5_0_2]`) (`m4_llm_calls == 0`).
- **Writes:** Commits each distinguishing witness as a sacred `Rung 0` node at `@rcg/lab/witness/<node_id>/<sha>` (`certainty=1.00`, `rung=0`, `sacred=True`, `deep_payload` carrying `WITNESS_TABLE_JSON:` + canonical `_canon_witness_for_json` dict) and registers a typed `evidence_for` `RCGConnector` edge (`@rcg/lab/witness/<node_id>/<sha>` -> `target_node_ref`) into `RCGConnectorRegistry` (`[0_5_0_1]`) and `ActiveRCGCircuit` (`[0_5_0_2]`) prior to reply.

## algorithm_and_logic

1. **Candidate & Probe Pool Construction (`m4_llm_calls == 0`):**
   - Collect seed witnesses from `M1` `@rcg/input_analysis/data/*` nodes and dereferenced contract examples via `extract_worked_examples_for_board` (`[0_5_3_1_3]`).
   - Invoke `AutoDataSynthesizer` deterministically over the target callable's parameter types and boundary categories (empty/zero/negative/extremum/malformed) to synthesize additional boundary probe inputs without neural calls.
2. **Boundary & Differential Execution:**
   - Execute `probe_callable_against_witnesses(candidate_fn, probe_witnesses)` and `verify_code_on_witness_pool(candidate_code, fn_name, pool_witnesses, extra_namespace=...)` to capture exact `(observed, observed_exc, passed)` outcomes alongside `expected` / `expected_exc`.
   - When comparing two competing implementations (e.g., `M3B` candidate vs. oracle/reference or `M3C` contract), retain every input where outputs or exception classes diverge as a distinguishing witness.
3. **Structured Report Formatting:**
   - Call `format_structured_witness_report(fn_name, distinguishing_witnesses)` to produce `# expected_io(...)`, literal Python `assert` / `# exception_witness:` lines, and the lossless `# WITNESS_TABLE_JSON:` footer encoded via `_encode_typed_json`.
4. **Sacred `Rung 0` Write-Before-Send Commit:**
   - For each retained `LeafWitness`, compute `sha = hashlib.sha256(json.dumps(_canon_witness_for_json(w), sort_keys=True).encode("utf-8")).hexdigest()[:16]` and form `witness_uri = f"@rcg/lab/witness/{safe_node_id}/{sha}"`.
   - Register `witness_uri` in `self.circuit` (`[0_5_0_2]`) with `designation="rung0_witness"`, `certainty=1.0`, `rung=0`, `sacred=True`, and attach a typed `evidence_for` `RCGConnector` edge (`[0_5_0_1]`) from `witness_uri` to `target_node_ref`.
   - Return strictly `List[str]` containing only committed `@rcg/lab/witness/...` URIs (zero raw-dict bypass).

## edge_cases_and_invariants

- **Zero Raw-Dict Bypass:** `emit_distinguishing_witness` MUST NEVER return raw witness dictionaries or unpersisted code blobs; callers receive strictly `@rcg/lab/witness/<node_id>/<sha>` URIs already committed to `ActiveRCGCircuit` (`[0_5_0_2]`).
- **Exception & Non-Crash Safety:** Candidate exceptions during boundary probing are caught and recorded in `observed_exc` rather than aborting witness generation.
- **Deterministic Deduplication:** Identical witness payloads hash to the same `<sha>` and idempotently update or reuse the existing `Rung 0` node without duplicating `evidence_for` edges.
- **Strict Zero-LLM Guarantee:** `m4_llm_calls == 0` and `m3_calls == 0` on all probing and formatting paths.

## co_node_boundaries

- **Upstream Premises:** Consumes `LeafWitness` (`[0_5_3_1_0]`), `extract_worked_examples_for_board` (`[0_5_3_1_3]`), and dereferenced `@rcg/...` contracts (`[0_5_1_1]`).
- **Co-Nodes:** Commits `Rung 0` nodes to `ActiveRCGCircuit` (`[0_5_0_2]`) and `evidence_for` edges to `RCGConnectorRegistry` (`[0_5_0_1]`).
- **Downstream Dependents:** Returned `@rcg/lab/witness/...` URIs are referenced inside `LabVerdict` (`[0_5_3_2_0]`), `RCGReferenceEnvelope` (`[0_5_1_0_1]`), and `M3B` `Way UP` repair slots (`[0_5_4_2_1]`).

## design

```yaml
inputs:
  - name: self
    type: MechanicalSolverBoard
    description: "MechanicalSolverBoard coordinator owning circuit and data_synthesizer."
  - name: target_node_ref
    type: str
    description: "Target @rcg/... node URI receiving evidence_for witness edges."
  - name: fn_name
    type: str
    description: "Target callable symbol name."
  - name: candidate_code
    type: str
    description: "Candidate Python source under probe."
  - name: seed_witnesses
    type: Sequence[LeafWitness]
    default: "()"
    kw_only: true
    description: "Existing LeafWitness records from M1 data nodes and M3C IO_CASES."
  - name: reference_fn
    type: Optional[Callable[..., Any]]
    default: "None"
    kw_only: true
    description: "Optional reference callable for differential input probing."
  - name: extra_namespace
    type: Optional[Dict[str, Any]]
    default: "None"
    kw_only: true
    description: "Optional helper execution namespace for verify_code_on_witness_pool."
outputs:
  name: witness_rcg_refs
  type: List[str]
  description: "Strictly @rcg/lab/witness/<node_id>/<sha> URIs committed as sacred Rung 0 nodes with evidence_for edges."
raises:
  - type: RuntimeError
    description: "Raised if self.circuit is None and Write-Before-Send Rung 0 commit cannot be performed."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.LeafWitness
    name: LeafWitness
    contract: "Structured witness representation encoded into WITNESS_TABLE_JSON and Rung 0 payloads."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Persists sacred Rung 0 @rcg/lab/witness/... nodes prior to reply."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
    name: connector
    contract: "Provides typed evidence_for RCGConnector edge linking witness URI to target_node_ref."
```

Phase B target: `Research/pyramid_graph_model/laboratory/mechanical_solvers.py` (`MechanicalSolverBoard.emit_distinguishing_witness`; compat `Research/pyramid_graph_model/leaf_solver_witness_bridge.py`).
