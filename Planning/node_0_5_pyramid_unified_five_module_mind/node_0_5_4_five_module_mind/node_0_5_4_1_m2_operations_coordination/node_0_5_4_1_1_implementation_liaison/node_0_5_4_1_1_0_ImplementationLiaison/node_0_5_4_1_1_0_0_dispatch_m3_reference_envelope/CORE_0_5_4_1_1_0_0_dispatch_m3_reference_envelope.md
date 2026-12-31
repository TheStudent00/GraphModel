---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison.ImplementationLiaison.dispatch_m3_reference_envelope
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: dispatch_m3_reference_envelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_1_implementation_liaison/node_0_5_4_1_1_0_ImplementationLiaison/node_0_5_4_1_1_0_0_dispatch_m3_reference_envelope/CORE_0_5_4_1_1_0_0_dispatch_m3_reference_envelope.md
super_node:
    name: ImplementationLiaison
    path: ../CORE_0_5_4_1_1_0_ImplementationLiaison.md
sub_nodes: []
---

# CORE 0_5_4_1_1_0_0 — dispatch_m3_reference_envelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison.ImplementationLiaison.dispatch_m3_reference_envelope
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ImplementationLiaison](../CORE_0_5_4_1_1_0_ImplementationLiaison.md)

## sub_nodes

*(none — leaf node)*

## definition

Selective `Global-Up` / `Global-Down` dispatch method on `ImplementationLiaison` (`Research/pyramid_graph_model/mind/m2/implementation_liaison.py`). Resolves target and supporting `@rcg/...` URIs (specification concepts, `@rcg/input_analysis/data/*` nodes, prior node contracts, `CONFLICT_FLAGGED_M3B_VS_M3C` conflict pointers, and `blames_sub_node` culprit refs), scrubs any ETA-tagged control ref, projects the `local_depth=0` latent anchor, validates a frozen `RCGReferenceEnvelope` via `assert_reference_only_envelope`, and dispatches to `M3A`, `M3B`, or `M3C`.

## signature_and_data_shapes

```python
def dispatch_m3_reference_envelope(
    self,
    *,
    bridge: TwoRCGBridge,
    backend: Any,
    sub_module: str,
    target_ref: str,
    ref_ids: Sequence[str] = (),
    control_ref: Optional[str] = "@rcg/ops/wave_queue",
    logistics_bus: Any = None,
    is_repair: bool = False,
) -> Dict[str, Any]:
    ...
```

- **Allowed `sub_module` Values:** `"m3a"` (`plan_architecture`, `dispatches`), `"m3b"` (`implement_node` / `repair_node`, `requests_build` / `requests_repair`), `"m3c"` (`author_tests`, `requests_test_authoring`).
- **Return Structure:** `{"liaison": "implementation_liaison", "sub_module": str, "woken": True, "local_depth_used": 0, "apex_latent_id": str, "leaf_latent_ids": List[str], "envelope": RCGReferenceEnvelope, "routed": Optional[Dict[str, Any]]}`.

## rcg_reads_and_writes

- **Reads:** Calls `bridge.dereference_rcg_refs((target_ref, *ref_ids))` (`O(1)`) to confirm every `@rcg/...` node is registered and extract live latent IDs for the single-step `Global-Up`/`Global-Down` liaison projection without re-encoding prose.
- **Writes (Write-Before-Send Verification):** Emits zero raw code/prose into the envelope; expects caller (`M1` / `M2.update_ops_rcg_state` / `M4`) to have already registered `target_ref`, `ref_ids`, and `@rcg/ops/wave_queue` in `[0_5_0]` prior to dispatch, failing loudly (`UNREGISTERED_RCG_REF`) if any handle is missing.

## algorithm_and_branching

1. **Sub-Module Routing & Token Selection:** Map `sub_module.lower()` to `(relation, intent)`:
   - `"m3a"` -> `("dispatches", "plan_architecture")`
   - `"m3b"` -> `("requests_repair", "repair_node")` if `is_repair` else `("requests_build", "implement_node")`
   - `"m3c"` -> `("requests_test_authoring", "author_tests")`
   - Any other value raises `ValueError(f"Unsupported M3 sub_module: {sub_module!r}")`.
2. **ETA Reference Firewall Scrubbing:** Verify `control_ref` does not match `_ETA_REF_SEGMENT_RE` (`budget`, `eta`, `chronology`); if `control_ref` is `@rcg/ops/budget` or `@rcg/ops/chronology`, raise `ReferenceOnlyViolationError(violation_code="ETA_FIREWALL_VIOLATION")` immediately rather than forwarding budget pointers to `code_builder`.
3. **Single-Step `local_depth=0` Projection:** Build a compact reference directive listing only canonical URI tokens (`target_ref` + `sub_module` + `intent`, verified pure via `rcg_ee.assert_lexical_purity`) and run `self.pyramid.forward(..., backend, bridge=bridge)` with `local_depth=0`.
4. **Construct & Validate `RCGReferenceEnvelope`:** Call `build_reference_envelope(sender_module="operations_coordinating", receiver_module="code_builder", sender_ref="@rcg/liaison/implementation_liaison", receiver_ref=f"@rcg/module/{sub_module.lower()}", target_ref=target_ref, ref_ids=tuple(ref_ids), relation=relation, intent=intent, control_ref=control_ref, liaison="implementation_liaison", bridge=bridge, verify_registered=True)`.
5. **Post-Validation & Bus Dispatch:** Execute `assert_reference_only_envelope(env, bridge=bridge, verify_registered=True)` and, if `logistics_bus` is supplied, route via `logistics_bus.route_logistics_envelope(env, bridge=bridge, urgency_llm=0.90)`.

## edge_cases_and_invariants

- **Strict `ETA` Isolation:** Even when `M2` holds active `@rcg/ops/budget` nodes, `dispatch_m3_reference_envelope` rejects any `ETA`-matching `control_ref` or `ref_id` with `ETA_FIREWALL_VIOLATION`.
- **Conflict & Blame Passthrough:** Unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` and `blames_sub_node` culprit refs travel strictly as `@rcg/...` URIs inside `ref_ids`, never as raw tracebacks or diff strings.
- **Zero `local_depth` Drift:** `l_res.local_depth_used == 0` on every invocation.

## design

```yaml
inputs:
  - name: self
    type: ImplementationLiaison
    description: "Bound local_depth=0 code_implementation_liaison instance."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Active RCG bridge validating Hub registration for target_ref, ref_ids, and control_ref."
  - name: backend
    type: Any
    kw_only: true
    description: "48-layer latent backend executing the local_depth=0 Global-Up/Down projection."
  - name: sub_module
    type: str
    kw_only: true
    description: "Target M3 sub-module identifier ('m3a', 'm3b', or 'm3c')."
  - name: target_ref
    type: str
    kw_only: true
    description: "Primary @rcg/... node URI to plan, build, repair, or test."
  - name: ref_ids
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Supporting @rcg/... URIs (spec, data, prior, conflict, and blame nodes)."
  - name: control_ref
    type: Optional[str]
    default: "'@rcg/ops/wave_queue'"
    kw_only: true
    description: "Non-ETA @rcg/ops/* control node URI (never @rcg/ops/budget or @rcg/ops/chronology)."
  - name: logistics_bus
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional MindLogisticsBus routing the validated RCGReferenceEnvelope."
  - name: is_repair
    type: bool
    default: "False"
    kw_only: true
    description: "Selects requests_repair/repair_node tokens instead of requests_build/implement_node for m3b."
outputs:
  name: dispatch_result
  type: Dict[str, Any]
  description: "Dispatch packet containing local_depth_used=0, latent handles, and validated RCGReferenceEnvelope."
raises:
  - type: ValueError
    description: "Raised on unknown M3 sub_module identifier."
  - type: ReferenceOnlyViolationError
    description: "Raised on unregistered @rcg/... URI or M3 ETA firewall violation."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
    name: build_reference_envelope
    contract: "Constructs and validates the frozen RCGReferenceEnvelope."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.route_logistics_envelope
    name: route_logistics_envelope
    contract: "Delivers the validated envelope to M3's inbox and stage transcript."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/implementation_liaison.py` (`ImplementationLiaison.dispatch_m3_reference_envelope`).
