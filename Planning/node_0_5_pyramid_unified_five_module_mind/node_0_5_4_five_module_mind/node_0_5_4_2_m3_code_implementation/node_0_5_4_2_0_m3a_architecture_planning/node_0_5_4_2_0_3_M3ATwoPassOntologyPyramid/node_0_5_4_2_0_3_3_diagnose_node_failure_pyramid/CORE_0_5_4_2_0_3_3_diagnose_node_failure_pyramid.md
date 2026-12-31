---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid.diagnose_node_failure_pyramid
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: diagnose_node_failure_pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/node_0_5_4_2_0_3_M3ATwoPassOntologyPyramid/node_0_5_4_2_0_3_3_diagnose_node_failure_pyramid/CORE_0_5_4_2_0_3_3_diagnose_node_failure_pyramid.md
super_node:
    name: M3ATwoPassOntologyPyramid
    path: ../CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_0_3_3 — diagnose_node_failure_pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid.diagnose_node_failure_pyramid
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

Advisory structural failure diagnoser for Phase-4 repair (`diagnose_node_failure_pyramid`). Operates strictly on one failing `20`–`40`-line `node` plus its `1`-hop `co-node` handles (refusing whole-file dumps), encodes bounded failure evidence and traces, computes `4D` `attention_gain_v1` weights across the target and its `1`-hop `co-nodes`, executes a canonical `V6` `_m3a_up_instruction` mix and `_DIAG_SYS` YAML decode, and writes an advisory diagnosis (`DIRECT=0.30`, strictly separated from `Rung 0` `M4` witnesses) into `[0_5_0]` before returning an `@rcg/...` reference.

## signature_and_data_shapes

```python
def diagnose_node_failure_pyramid(
    self,
    failing_node_id: str,
    failure_report: str,
    counterexample_trace: str = "",
    round_idx: int = 1,
    raw_source_dump: Optional[str] = None,
) -> NodeFailureDiagnosis:
    ...
```
- `failing_node_id`: Known `@rcg/...` / `OntologyNodeSpec` identifier present in `self._nodes`.
- `failure_report`: Scoped failure report (`<= 80` lines).
- `counterexample_trace`: Optional failing counterexample trace string.
- `round_idx`: Repair round index (`>= 1`).
- `raw_source_dump`: Optional bounded snippet (`<= 60` lines; monolithic dumps raise `ValueError`).
- Return artifact (`NodeFailureDiagnosis` backed by Hub ref `@rcg/diag/<failing_node_id>/r<round_idx>`): carries `root_cause`, `co_node_contract_alignment`, `implicated_nodes`, `requires_structural_resplit`, `diagnosis_latent_id`, `negative_constraint_id`, and `advisory_certainty=0.30`.

## rcg_reads_and_writes

- **Reads:** Looks up `target` and its `1`-hop `co-nodes` (`co_node_ids + co_node_contracts.keys()`) inside `self._nodes` and `self.rcg_circuit.headers`, computing `compute_kv_attention_gains` (`[0_5_0_3]`) and attaching front-door notes excluding `failing_node_id`.
- **Writes (`DIRECT=0.30` Advisory Separation):** Registers `neg::diag::<failing_node_id>::r<round_idx>` into `self.rcg_circuit` (`[0_5_0_2]`) with explicit advisory provenance (`DIRECT=0.30`, `tier="advisory_m3a"`, never `Rung 0`), adds a `falsifies` `RCGConnector` edge to `failing_node_id`, elevates `mismatch_tension` on the target header, and stores the `@rcg/diag/...` record in `[0_5_0]` for Reference-Only retrieval.

## algorithm_and_branching

1. **Scope Guards:** Raise `ValueError` if `failing_node_id` is unknown, if `raw_source_dump` exceeds `60` lines, or if `failure_report` exceeds `80` lines.
2. **Evidence Encoding & `4D` Gain Weighting:** Encode `(function, failure_report, counterexample_trace)` via `encode_batch` and compute `compute_kv_attention_gains` over `WarmHeader`s for `failing_node_id` and its `1`-hop `co-nodes`.
3. **Canonical `V6` Mix & YAML Diagnosis Decode:** Mix `target.latent_id` with `[ev_lid] + one_hop_handles` using `_m3a_up_instruction`, apply front-door context, and decode `_DIAG_SYS` YAML (`root_cause`, `interface_alignment`, `implicated_functions`, `needs_redesign`).
4. **Lexicon Sanitization & Advisory Hub Commit:** Sanitize text via `sanitize_planplan_text`, register `neg::diag::<failing_node_id>::r<round_idx>` (`DIRECT=0.30`, strictly separated from `Rung 0` `M4` witnesses), commit `@rcg/diag/...` into `[0_5_0]`, and return the `@rcg/...`-backed `NodeFailureDiagnosis`.

## edge_cases_and_invariants

- **Anti-Monolith Enforcement:** Rejecting `> 60`-line dumps and `> 80`-line reports guarantees diagnostic focus stays strictly local (`1`-hop `co-node` neighborhood).
- **Advisory Certainty Ceiling (`DIRECT=0.30`):** `M3A` structural diagnoses remain advisory hypotheses (`0.30`) so they can guide `M3B` repair without ever overriding `Rung 0` (`DIRECT=1.00`) `M4` empirical witnesses.
- **Fallback Resilience:** When decoded YAML omits optional keys, synthesizes a non-empty `root_cause` and `co_node_contract_alignment` citing `failing_node_id` and its `1`-hop `co-node` contract keys.

## design

```yaml
inputs:
  - name: self
    type: M3ATwoPassOntologyPyramid
    description: "Active M3A planner holding _nodes and rcg_circuit."
  - name: failing_node_id
    type: str
    description: "Identifier of the single failing 20-40 line node."
  - name: failure_report
    type: str
    description: "Scoped failure report (<= 80 lines)."
  - name: counterexample_trace
    type: str
    default: '""'
    description: "Optional failing execution trace."
  - name: round_idx
    type: int
    default: "1"
    description: "Repair iteration counter."
  - name: raw_source_dump
    type: Optional[str]
    default: "None"
    description: "Optional bounded snippet (<= 60 lines; monolithic dumps rejected)."
outputs:
  name: diagnosis
  type: NodeFailureDiagnosis
  description: "Advisory diagnosis (DIRECT=0.30) registered in [0_5_0] and addressable by @rcg/... URI."
raises:
  - type: ValueError
    description: "Raised when failing_node_id is unknown, raw_source_dump > 60 lines, or failure_report > 80 lines."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_up_instruction
    name: _m3a_up_instruction
    contract: "Supplies canonical V6 upward instruction for failure diagnosis mixing."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: "Enforces advisory DIRECT=0.30 separation from Rung 0 M4 empirical witnesses."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (`M3ATwoPassOntologyPyramid.diagnose_node_failure_pyramid`).
