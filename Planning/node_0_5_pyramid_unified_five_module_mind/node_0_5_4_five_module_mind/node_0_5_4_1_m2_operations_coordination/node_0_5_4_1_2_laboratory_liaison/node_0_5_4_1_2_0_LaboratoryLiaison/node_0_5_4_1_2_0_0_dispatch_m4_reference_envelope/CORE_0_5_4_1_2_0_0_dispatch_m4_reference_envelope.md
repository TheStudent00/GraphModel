---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison.LaboratoryLiaison.dispatch_m4_reference_envelope
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: dispatch_m4_reference_envelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_2_laboratory_liaison/node_0_5_4_1_2_0_LaboratoryLiaison/node_0_5_4_1_2_0_0_dispatch_m4_reference_envelope/CORE_0_5_4_1_2_0_0_dispatch_m4_reference_envelope.md
super_node:
    name: LaboratoryLiaison
    path: ../CORE_0_5_4_1_2_0_LaboratoryLiaison.md
sub_nodes: []
---

# CORE 0_5_4_1_2_0_0 — dispatch_m4_reference_envelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison.LaboratoryLiaison.dispatch_m4_reference_envelope
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [LaboratoryLiaison](../CORE_0_5_4_1_2_0_LaboratoryLiaison.md)

## sub_nodes

*(none — leaf node)*

## definition

Reference-only verification dispatcher on `LaboratoryLiaison` (`Research/pyramid_graph_model/mind/m2/laboratory_liaison.py`). Assembles a validated `RCGReferenceEnvelope` (`relation="submits_for_verification"`, `intent="verify_node"`) pointing to candidate implementation `@rcg/...` refs, `M3C` `IO_CASES` refs, and `M1` `@rcg/input_analysis/data/*` refs, dispatches to zero-LLM `M4`, and collects returned `@rcg/...` verdict and `blames_sub_node` URIs.

## signature_and_data_shapes

```python
def dispatch_m4_reference_envelope(
    self,
    *,
    bridge: TwoRCGBridge,
    backend: Any,
    candidate_ref: str,
    test_refs: Sequence[str] = (),
    data_refs: Sequence[str] = (),
    control_ref: Optional[str] = "@rcg/ops/wave_queue",
    logistics_bus: Any = None,
    lab_executor: Optional[Callable[[RCGReferenceEnvelope], Any]] = None,
) -> Dict[str, Any]:
    ...
```

- **Return Structure:** `{"liaison": "laboratory_liaison", "woken": True, "local_depth_used": 0, "apex_latent_id": str, "request_envelope": RCGReferenceEnvelope, "verdict_ref": Optional[str], "blame_refs": List[str], "response_envelope": Optional[RCGReferenceEnvelope]}`.

## rcg_reads_and_writes

- **Reads:** Confirms via `bridge.dereference_rcg_refs((candidate_ref, *test_refs, *data_refs))` (`O(1)`) that candidate code, `M3C` tests, and `M1` `@rcg/input_analysis/data/*` artifacts are registered before dispatching; if `lab_executor` returns a verdict `RCGReferenceEnvelope`, validates it via `assert_reference_only_envelope` and extracts `verdict_ref` + `blame_refs`.
- **Writes:** Zero direct code or verdict mutation inside `LaboratoryLiaison`; `M4` owns writing `@rcg/lab/verdict/*`, `blames_sub_node`, and `StratifiedMaxSAT` belief updates into `[0_5_0]`.

## algorithm_and_branching

1. **Ref Aggregation & Data Provenance Check:** Merge `test_refs` and `data_refs` into `merged_refs = tuple(dict.fromkeys((*test_refs, *data_refs)))`, verifying every element in `data_refs` uses the canonical `@rcg/input_analysis/data/` prefix when non-empty.
2. **Construct & Validate Request Envelope:** Build `req_env = build_reference_envelope(sender_module="operations_coordinating", receiver_module="laboratory", sender_ref="@rcg/liaison/laboratory_liaison", receiver_ref="@rcg/module/laboratory", target_ref=candidate_ref, ref_ids=merged_refs, relation="submits_for_verification", intent="verify_node", control_ref=control_ref, liaison="laboratory_liaison", bridge=bridge, verify_registered=True)`.
3. **Single-Step `local_depth=0` Projection:** Project a pure reference-only directive (`target=candidate_ref`, `tests=len(test_refs)`, `data=len(data_refs)`) through `self.pyramid.forward(..., backend, bridge=bridge)` at `local_depth=0`.
4. **Bus Routing & Zero-LLM `M4` Execution:** If `logistics_bus` is supplied, enqueue `req_env` via `logistics_bus.route_logistics_envelope(req_env, bridge=bridge, urgency_llm=0.90)`. If `lab_executor` is provided, invoke `raw_resp = lab_executor(req_env)`, assert `assert_reference_only_envelope(raw_resp, bridge=bridge, verify_registered=True)`, and extract `verdict_ref = raw_resp.target_ref` plus any `blame_refs` matching `@rcg/lab/blame/` or linked via `blames_sub_node`.
5. **Return Reference-Only Result:** Return `dispatch_result` carrying exclusively `@rcg/...` URIs and validated `RCGReferenceEnvelope` objects (never raw tracebacks or stdout).

## edge_cases_and_invariants

- **Strict Traceback Firewall:** If `lab_executor` attempts to return a raw dict containing `"traceback"`, `"report"`, or `"code"`, `assert_reference_only_envelope` fails immediately with `FORBIDDEN_PAYLOAD_KEY` / `NON_ENVELOPE_OBJECT`.
- **Unregistered Fixture Rejection:** Any `data_ref` or `test_ref` missing from `bridge` fails `build_reference_envelope` with `UNREGISTERED_RCG_REF`.
- **Zero `M4` LLM Calls:** `LaboratoryLiaison` passes only references and does not trigger generative LLM calls inside `M4`.

## design

```yaml
inputs:
  - name: self
    type: LaboratoryLiaison
    description: "Bound local_depth=0 laboratory_liaison instance."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Active RCG bridge validating candidate_ref, test_refs, and data_refs."
  - name: backend
    type: Any
    kw_only: true
    description: "48-layer latent backend executing local_depth=0 projection."
  - name: candidate_ref
    type: str
    kw_only: true
    description: "Target @rcg/... URI of the candidate implementation node under test."
  - name: test_refs
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Registered M3C IO_CASES and property-test @rcg/... URIs."
  - name: data_refs
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Registered M1 @rcg/input_analysis/data/* verbatim fixture URIs."
  - name: control_ref
    type: Optional[str]
    default: "'@rcg/ops/wave_queue'"
    kw_only: true
    description: "Optional @rcg/ops/* control URI."
  - name: logistics_bus
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional MindLogisticsBus routing the verification request."
  - name: lab_executor
    type: Optional[Callable[[RCGReferenceEnvelope], Any]]
    default: "None"
    kw_only: true
    description: "Optional M4 callable consuming req_env and returning a verdict/blame RCGReferenceEnvelope."
outputs:
  name: lab_dispatch_result
  type: Dict[str, Any]
  description: "Validated request_envelope, optional response_envelope, verdict_ref, and blame_refs."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if candidate_ref, test_refs, data_refs, or M4 response violates reference-only validation."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Enforced on both outbound M2 -> M4 request and inbound M4 -> M2 verdict/blame envelope."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "Supplies @rcg/lab/verdict/* and blames_sub_node refs consumed after execution."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/laboratory_liaison.py` (`LaboratoryLiaison.dispatch_m4_reference_envelope`).
