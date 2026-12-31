---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.check_and_escalate_if_overrun
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: check_and_escalate_if_overrun
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_0_coordinator/node_0_5_4_1_0_0_M2OperationsCoordinatingModule/node_0_5_4_1_0_0_2_check_and_escalate_if_overrun/CORE_0_5_4_1_0_0_2_check_and_escalate_if_overrun.md
super_node:
    name: M2OperationsCoordinatingModule
    path: ../CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md
sub_nodes: []
---

# CORE 0_5_4_1_0_0_2 — check_and_escalate_if_overrun

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.check_and_escalate_if_overrun
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M2OperationsCoordinatingModule](../CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md)

## sub_nodes

*(none — leaf node)*

## definition

Budget-overrun detector and solved-vs-open escalation dispatcher (`check_and_escalate_if_overrun` in `lossless_trinity_pyramid.py:1979-2018` upgraded to Phase B reference-only messaging). Inspects `@rcg/ops/budget` (`turns_elapsed > eta_build + eta_debug + buffer`), partitions completed versus unresolved `@rcg/...` node references, commits an escalation state snapshot to `@rcg/ops/escalation`, and dispatches an `RCGReferenceEnvelope` to `M5` via `DeliveryLiaison`.

## signature_and_data_shapes

```python
def check_and_escalate_if_overrun(
    self,
    bridge: TwoRCGBridge,
    backend: Any,
    *,
    turns_elapsed: int,
    solved_node_refs: Sequence[str],
    open_node_refs: Sequence[str],
    target_ref: str = "@rcg/input_analysis/overview",
    delivery_liaison: Optional[DeliveryLiaison] = None,
    logistics_bus: Any = None,
    reason: str = "",
) -> Optional[Dict[str, Any]]:
    ...
```

- **Return Structure:** `None` when `turns_elapsed <= total_budget`; otherwise `{"overrun_escalated": True, "turns_elapsed": int, "total_budget": float, "solved_node_refs": List[str], "open_node_refs": List[str], "escalation_ref": "@rcg/ops/escalation", "envelope": RCGReferenceEnvelope, "dispatched": Dict[str, Any]}`.

## rcg_reads_and_writes

- **Reads:** Dereferences `@rcg/ops/budget` (or reads `_hidden_budget_ledger`) and verifies `solved_node_refs` and `open_node_refs` exist in `bridge.circuit.headers`.
- **Writes (Write-Before-Send):** Sets `_hidden_budget_ledger["overrun_escalated"] = True`, updates `@rcg/ops/budget`, and writes `@rcg/ops/escalation` containing the partitioned `solved_node_refs`, `open_node_refs`, `turns_elapsed`, `total_budget`, and deterministic `eff_reason` BEFORE invoking `delivery_liaison.dispatch_m5_reference_envelope`.

## algorithm_and_branching

1. **Budget Threshold Comparison:** Update `turns_elapsed` in `@rcg/ops/budget` and `_hidden_budget_ledger`; compute `total_budget = eta_build + eta_debug + buffer`. If `int(turns_elapsed) <= total_budget`, return `None` without waking `delivery_liaison`.
2. **Partition Solved vs. Open Node References:** Deduplicate `solved_node_refs` and `open_node_refs` while ensuring no `@rcg/...` URI appears in both sets (open wins if still carrying unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` or unverified status).
3. **Commit `@rcg/ops/escalation`:** Construct `eff_reason = reason.strip() or f"Turn budget overrun ({turns_elapsed} > {total_budget:.2f}); solved={len(solved_node_refs)}, open={len(open_node_refs)}."`. Persist `@rcg/ops/escalation` inside `bridge.vault` and `bridge.circuit` with `guards_reachability_of` links to `open_node_refs` and `verifies` links to `solved_node_refs`.
4. **Wake `DeliveryLiaison` with Reference-Only Envelope:** Invoke `delivery_liaison.dispatch_m5_reference_envelope(bridge=bridge, backend=backend, target_ref=target_ref, settled_refs=solved_node_refs, open_refs=open_node_refs, control_ref="@rcg/ops/escalation", logistics_bus=logistics_bus, intent="assemble_delivery")` so `M5` compiles a deterministic `solved_vs_open_escalation` package strictly from Hub refs.

## edge_cases_and_invariants

- **Boundary Exactness (`<=` vs `>`):** `turns_elapsed == total_budget` does NOT trigger escalation (`return None`); strictly `turns_elapsed > total_budget` triggers overrun escalation.
- **Zero Raw Code/Traceback Leakage:** Neither `solved_node_refs` nor `eff_reason` embeds inline code dumps or test tracebacks in the `RCGReferenceEnvelope`; `M5` dereferences settled/open code directly from `[0_5_0]`.
- **Single-Step `local_depth=0` Dispatch:** Wakes only `delivery_liaison` (`output_liaison`), leaving `implementation_liaison` and `laboratory_liaison` dormant.

## design

```yaml
inputs:
  - name: self
    type: M2OperationsCoordinatingModule
    description: "Coordinator instance checking budget counters."
  - name: bridge
    type: TwoRCGBridge
    description: "Active RCG bridge holding @rcg/ops/budget, solved nodes, and open nodes."
  - name: backend
    type: Any
    description: "48-layer latent backend passed to DeliveryLiaison projection."
  - name: turns_elapsed
    type: int
    kw_only: true
    description: "Observed execution turns compared against eta_build + eta_debug + buffer."
  - name: solved_node_refs
    type: Sequence[str]
    kw_only: true
    description: "Verified @rcg/... URIs eligible for solved delivery partition."
  - name: open_node_refs
    type: Sequence[str]
    kw_only: true
    description: "Unresolved or conflicted @rcg/... URIs listed in the open partition."
  - name: target_ref
    type: str
    default: "'@rcg/input_analysis/overview'"
    kw_only: true
    description: "Primary root @rcg/... URI delivered or escalated to M5."
  - name: delivery_liaison
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Dedicated local_depth=0 DeliveryLiaison dispatching the M5 RCGReferenceEnvelope."
  - name: logistics_bus
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional MindLogisticsBus routing the validated escalation envelope to M5."
  - name: reason
    type: str
    default: "''"
    kw_only: true
    description: "Optional explicit overrun reason recorded inside @rcg/ops/escalation."
outputs:
  name: escalation_outcome
  type: Optional[Dict[str, Any]]
  description: "None within budget, or overrun escalation telemetry and validated M5 RCGReferenceEnvelope."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if any solved_node_ref, open_node_ref, or @rcg/ops/escalation fails Hub registration checks."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison.DeliveryLiaison.dispatch_m5_reference_envelope
    name: dispatch_m5_reference_envelope
    contract: "Sends the validated solved-vs-open RCGReferenceEnvelope to zero-LLM M5."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/coordinator.py` (`M2OperationsCoordinatingModule.check_and_escalate_if_overrun`).
