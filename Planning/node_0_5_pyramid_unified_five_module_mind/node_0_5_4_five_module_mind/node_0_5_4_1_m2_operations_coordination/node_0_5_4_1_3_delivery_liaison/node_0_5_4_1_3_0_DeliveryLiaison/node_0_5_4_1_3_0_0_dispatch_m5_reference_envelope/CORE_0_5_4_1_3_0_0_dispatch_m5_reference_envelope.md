---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison.DeliveryLiaison.dispatch_m5_reference_envelope
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: dispatch_m5_reference_envelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_3_delivery_liaison/node_0_5_4_1_3_0_DeliveryLiaison/node_0_5_4_1_3_0_0_dispatch_m5_reference_envelope/CORE_0_5_4_1_3_0_0_dispatch_m5_reference_envelope.md
super_node:
    name: DeliveryLiaison
    path: ../CORE_0_5_4_1_3_0_DeliveryLiaison.md
sub_nodes: []
---

# CORE 0_5_4_1_3_0_0 — dispatch_m5_reference_envelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison.DeliveryLiaison.dispatch_m5_reference_envelope
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [DeliveryLiaison](../CORE_0_5_4_1_3_0_DeliveryLiaison.md)

## sub_nodes

*(none — leaf node)*

## definition

Final-delivery dispatch method on `DeliveryLiaison` (`Research/pyramid_graph_model/mind/m2/delivery_liaison.py`). Assembles a validated `RCGReferenceEnvelope` carrying settled `@rcg/...` target URIs, any remaining open or `CONFLICT_FLAGGED_M3B_VS_M3C` URIs (on overrun escalation), and `@rcg/ops/*` telemetry/escalation refs to zero-LLM `M5` (`[0_5_4_4]`) with strict canon compliance.

## signature_and_data_shapes

```python
def dispatch_m5_reference_envelope(
    self,
    *,
    bridge: TwoRCGBridge,
    backend: Any,
    target_ref: str,
    settled_refs: Sequence[str] = (),
    open_refs: Sequence[str] = (),
    conflict_refs: Sequence[str] = (),
    control_ref: Optional[str] = "@rcg/ops/budget",
    logistics_bus: Any = None,
    intent: str = "assemble_delivery",
) -> Dict[str, Any]:
    ...
```

- **Allowed `relation` / `intent` Tokens:** Uses `relation="delivers_settled"` (when `not open_refs and not conflict_refs`) or `relation="dispatches"` (when escalated with open/conflict refs), with `intent="assemble_delivery"`.
- **Return Structure:** `{"liaison": "delivery_liaison", "woken": True, "local_depth_used": 0, "apex_latent_id": str, "delivery_mode": "verified_full" | "solved_vs_open_escalation", "envelope": RCGReferenceEnvelope, "routed": Optional[Dict[str, Any]]}`.

## rcg_reads_and_writes

- **Reads:** Calls `bridge.dereference_rcg_refs((target_ref, *settled_refs, *open_refs, *conflict_refs))` (`O(1)`) plus `control_ref` (`@rcg/ops/budget` or `@rcg/ops/escalation`) to confirm every node is registered in `[0_5_0]` and inspect `Rung 0` settlement status. Note that `M5` IS permitted to receive `@rcg/ops/budget` and `@rcg/ops/escalation` (the ETA firewall applies strictly to `M3` / `code_builder`).
- **Writes:** Zero inline source-code compilation inside `DeliveryLiaison`; `M5` reads the dereferenced settled/open/conflict nodes on its side to compile final artifacts and `MindsEye` telemetry.

## algorithm_and_branching

1. **Canon & Endpoint Validation:** Verify `intent == "assemble_delivery"` and confirm `target_ref` and all `settled_refs` / `open_refs` / `conflict_refs` pass `rcg_ee.assert_lexical_purity` and contain zero banned condensation terms.
2. **Mode & Relation Selection:** Merge `merged_refs = tuple(dict.fromkeys((*settled_refs, *open_refs, *conflict_refs)))`. If `open_refs` or `conflict_refs` is non-empty, set `delivery_mode = "solved_vs_open_escalation"` and `relation = "dispatches"`; otherwise verify `target_ref` (or every `settled_ref`) carries solved status and set `delivery_mode = "verified_full"`, `relation = "delivers_settled"`.
3. **Single-Step `local_depth=0` Anchor Projection:** Construct a canon-pure coordinate brief (`f"Delivery anchor for {target_ref}: mode={delivery_mode}, settled={len(settled_refs)}, open={len(open_refs)}."`), verify lexical purity, and project through `self.pyramid.forward(..., backend, bridge=bridge)` at `local_depth=0`.
4. **Construct & Validate `RCGReferenceEnvelope`:** Call `build_reference_envelope(sender_module="operations_coordinating", receiver_module="final_delivery", sender_ref="@rcg/liaison/delivery_liaison", receiver_ref="@rcg/module/final_delivery", target_ref=target_ref, ref_ids=merged_refs, relation=relation, intent="assemble_delivery", control_ref=control_ref, liaison="delivery_liaison", bridge=bridge, verify_registered=True)` and assert `assert_reference_only_envelope`.
5. **Bus Routing:** If `logistics_bus` is supplied, route via `logistics_bus.route_logistics_envelope(env, bridge=bridge, urgency_llm=0.90)` and return `{"liaison": "delivery_liaison", "woken": True, "local_depth_used": 0, "apex_latent_id": l_res.apex_handle.latent_id, "delivery_mode": delivery_mode, "envelope": env, "routed": routed}`.

## edge_cases_and_invariants

- **Authorized `@rcg/ops/*` Access:** Unlike `ImplementationLiaison`, `DeliveryLiaison` is explicitly authorized to pass `control_ref="@rcg/ops/budget"` or `"@rcg/ops/escalation"` so zero-LLM `M5` can emit exact `MindsEye` ETA efficiency telemetry.
- **Zero-LLM `M5` Isolation:** `DeliveryLiaison` never calls `M5` with raw inline code strings or prose reports; `M5` dereferences settled code and conflict telemetry directly from `bridge`.
- **Canon Hygiene:** Zero condensation-verb phrasing appears in `DeliveryLiaison` briefs or envelope attributes.

## design

```yaml
inputs:
  - name: self
    type: DeliveryLiaison
    description: "Bound local_depth=0 final_delivery_liaison instance."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Active RCG bridge validating settled, open, conflict, and @rcg/ops/* URIs."
  - name: backend
    type: Any
    kw_only: true
    description: "48-layer latent backend executing local_depth=0 delivery anchor projection."
  - name: target_ref
    type: str
    kw_only: true
    description: "Root @rcg/... URI being assembled for final or escalated delivery."
  - name: settled_refs
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Rung-0 verified @rcg/... node URIs included in the final deliverable."
  - name: open_refs
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Unresolved @rcg/... URIs included when escalated on budget overrun."
  - name: conflict_refs
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Unresolved CONFLICT_FLAGGED_M3B_VS_M3C @rcg/... URIs surfaced in escalated delivery telemetry."
  - name: control_ref
    type: Optional[str]
    default: "'@rcg/ops/budget'"
    kw_only: true
    description: "@rcg/ops/budget or @rcg/ops/escalation control URI consumed by zero-LLM M5."
  - name: logistics_bus
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional MindLogisticsBus routing the validated M2 -> M5 envelope."
  - name: intent
    type: str
    default: "'assemble_delivery'"
    kw_only: true
    description: "Closed envelope intent token ('assemble_delivery')."
outputs:
  name: delivery_dispatch_result
  type: Dict[str, Any]
  description: "Dispatch result with delivery_mode, local_depth_used=0, apex_latent_id, and validated M5 RCGReferenceEnvelope."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if any settled/open/conflict/control URI is unregistered or malformed."
  - type: ValueError
    description: "Raised if intent violates closed delivery token rules or lexical purity fails."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery
    name: m5_final_delivery
    contract: "Dereferences settled, conflict, and @rcg/ops/* URIs from this envelope to write final deliverable artifacts."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
    name: build_reference_envelope
    contract: "Constructs and pre-validates the frozen M2 -> M5 RCGReferenceEnvelope."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/delivery_liaison.py` (`DeliveryLiaison.dispatch_m5_reference_envelope`).
