---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.rewrite_from_repair_report
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: rewrite_from_repair_report
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/node_0_5_4_2_1_0_M3BTodoDepthPyramid/node_0_5_4_2_1_0_4_rewrite_from_repair_report/CORE_0_5_4_2_1_0_4_rewrite_from_repair_report.md
super_node:
    name: M3BTodoDepthPyramid
    path: ../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_1_0_4 — rewrite_from_repair_report

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.rewrite_from_repair_report
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M3BTodoDepthPyramid](../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Coherent whole-`node` rewrite synthesizer and Write-Before-Send Hub committer (`rewrite_from_repair_report`). Consumes the plain-English Repair Report (or short-circuit patch) produced by `run_repair_report_3d_pyramid`, synthesizes one coherent whole-callable rewrite preserving the locked `def` header, exact flat return shape, and required `sub_node` delegation without redefining helpers, sanitizes the result via `sanitize_generated_code`, checks AST/non-stub/unbound-name/forbidden-call invariants, commits updated code, failure lessons, and implicated `sub_node` blame records into `[0_5_0]`, and returns strictly `@rcg/...` refs via `RCGReferenceEnvelope`.

## signature_and_data_shapes

```python
def rewrite_from_repair_report(
    self,
    node: OntologyNodeSpec | PlanPlanNodeSpec,
    buggy_code: str,
    repair_report_text: str,
    report_context: Dict[str, Any],
    backend: Any,
    bridge: TwoRCGBridge,
    *,
    evidence_items: Sequence[str] = (),
    extra_known_globals: Optional[Set[str]] = None,
    forbidden_unbuilt_ancestors: Sequence[str] = (),
    rewrite_hook: Optional[Callable[..., str]] = None,
    tick: int = 0,
) -> RCGReferenceEnvelope:
    ...
```
- `repair_report_text` & `report_context`: Repair Report and 3D latent handles/gains/short-circuit bundle returned by `run_repair_report_3d_pyramid`.
- Return value: Validated `RCGReferenceEnvelope` (`sender_module="code_builder"`, `receiver_module="operations_coordinating"`, `target_ref="@rcg/node/<node_id>"`, `ref_ids` pointing to updated code, lesson, and any `blames_sub_node` Hub URIs).

## rcg_reads_and_writes

- **Reads:** Uses `report_context` (`global_apex_id`, `down_latent_ids`, `pyramid_gains`, `implicated_sub_nodes`) plus front-door `E4b` notes (`_apply_front_door_context`).
- **Writes (`Write-Before-Send`):** Stores the accepted `repaired_code`, `difflib` changed line numbers, failure lesson node `@rcg/lesson/<node_id>`, and for every implicated `sub_node` registers a typed `blames_sub_node` `RCGConnector` edge plus `NegativeConstraint` metadata inside `ActiveRCGCircuit` (`[0_5_0_2]`) and `TwoRCGBridge` (`[0_5_0_0]`) BEFORE calling `build_reference_envelope`.

## algorithm_and_branching

1. **Short-Circuit Fast Path:** If `report_context.get("short_circuited")` is `True`, take `short_circuit_fix` directly as the raw candidate without invoking `generate`.
2. **Whole-`node` Rewrite Prompt & Generation:** Otherwise construct the plain-English rewrite prompt combining `buggy_code`, `repair_report_text`, and `evidence_items`, preserving required `sub_node` calls and locked `node_sig`. Invoke `rewrite_hook` or `backend.generate` (`ast_grammar_mode=True` with `temperature=0.2` fallback).
3. **Deterministic Sanitization & Guard Suite:** Pass the candidate through `sanitize_generated_code` (stripping fences, instruction echoes, future-annotation pragmas, and redefined dependency shadows; unwrapping owner-class methods; restoring locked signature headers). Verify: `ast.parse`, target symbol defined, non-stub, zero new forbidden later-wave calls, zero scalar return-shape double-wrapping, and zero newly introduced unbound names.
4. **Diff Telemetry & Write-Before-Send Hub Commit:** If all guards pass, compute changed/noop line numbers via `difflib.SequenceMatcher`, commit updated code, failure lesson, and `blames_sub_node` connectors into `[0_5_0]`, and return a validated `RCGReferenceEnvelope` carrying strictly `@rcg/...` URIs (falling back cleanly to `buggy_code` recorded as unresolved if all rewrite attempts fail validation).

## edge_cases_and_invariants

- **Zero Raw Code/Traceback Leakage:** No raw Python source, tracebacks, or Repair Report prose ever crosses the outbound `RCGReferenceEnvelope`.
- **Blame Attribution Accuracy:** When `repair_report_text` implicates a called `sub_node`, `M3B` preserves valid caller delegation rather than silently deleting the helper call and writes a `blames_sub_node` record so `M2`/`M4` can schedule repair on the blamed helper.
- **Locked Signature Invariance:** Parameter names and annotations match the settled `M3A` contract after sanitization.

## design

```yaml
inputs:
  - name: self
    type: M3BTodoDepthPyramid
    description: "Active M3B engine instance."
  - name: node
    type: "Union[OntologyNodeSpec, PlanPlanNodeSpec]"
    description: "Target node receiving the whole-node rewrite."
  - name: buggy_code
    type: str
    description: "Original failing Python source."
  - name: repair_report_text
    type: str
    description: "Plain-English Repair Report from run_repair_report_3d_pyramid."
  - name: report_context
    type: Dict[str, Any]
    description: "3D pyramid latent handles, gains, short-circuit state, and implicated sub_node cues."
  - name: backend
    type: Any
    description: "48-layer KV backend."
  - name: bridge
    type: TwoRCGBridge
    description: "Central Active RCG Hub bridge for Write-Before-Send persistence."
  - name: evidence_items
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Dereferenced M4 failure and co-node contract evidence strings."
  - name: extra_known_globals
    type: Optional[Set[str]]
    default: "None"
    kw_only: true
    description: "Known module-level symbols permitted in unbound-name guard."
  - name: forbidden_unbuilt_ancestors
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Later-wave super_node symbols prohibited from premature invocation."
  - name: rewrite_hook
    type: Optional[Callable[..., str]]
    default: "None"
    kw_only: true
    description: "Optional deterministic test hook overriding rewrite generation."
  - name: tick
    type: int
    default: "0"
    kw_only: true
    description: "Monotonic logistics bus tick for outbound envelope construction."
outputs:
  name: rewrite_envelope
  type: RCGReferenceEnvelope
  description: "Reference-only envelope citing updated @rcg/node/*, failure lesson, and blame URIs."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if outbound envelope fails Write-Before-Send or reference-only checks."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.run_repair_report_3d_pyramid
    name: run_repair_report_3d_pyramid
    contract: "Supplies Repair Report text, 3D KV handles, and short-circuit fix bundle."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.sanitize_generated_code
    name: sanitize_generated_code
    contract: "Sanitizes rewritten Python code and restores locked signature headers before Hub commit."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
    name: build_reference_envelope
    contract: "Builds and validates the outbound reference-only RCGReferenceEnvelope after Write-Before-Send."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (`M3BTodoDepthPyramid.rewrite_from_repair_report`).
