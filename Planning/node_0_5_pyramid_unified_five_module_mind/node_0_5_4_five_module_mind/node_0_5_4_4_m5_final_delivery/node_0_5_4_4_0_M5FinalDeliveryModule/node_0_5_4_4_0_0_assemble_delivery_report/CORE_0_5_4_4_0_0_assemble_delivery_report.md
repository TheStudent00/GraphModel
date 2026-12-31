---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.M5FinalDeliveryModule.assemble_delivery_report
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: assemble_delivery_report
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_4_m5_final_delivery/node_0_5_4_4_0_M5FinalDeliveryModule/node_0_5_4_4_0_0_assemble_delivery_report/CORE_0_5_4_4_0_0_assemble_delivery_report.md
super_node:
    name: M5FinalDeliveryModule
    path: ../CORE_0_5_4_4_0_M5FinalDeliveryModule.md
sub_nodes: []
---

# CORE 0_5_4_4_0_0 — assemble_delivery_report

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.M5FinalDeliveryModule.assemble_delivery_report
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M5FinalDeliveryModule](../CORE_0_5_4_4_0_M5FinalDeliveryModule.md)

## sub_nodes

*(none — leaf node)*

## definition

Strictly zero-LLM (`m5_llm_calls == 0`) exit outer-door compiler: dereferences a settled `delivery_liaison` `RCGReferenceEnvelope` in `O(1)` via `TwoRCGBridge.dereference_rcg_refs`, compiles settled verified code plus `M5DeliveryReport` (honestly surfacing verified symbols, `structural-only` caveats, open failures, and unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` nodes), and atomically writes `stage_05_m5_report.json` and `stage_05_m5_report.md` to disk as the sole exit outer-door exception.

## signature_and_data_shapes

```python
def assemble_delivery_report(
    self,
    envelope: RCGReferenceEnvelope,
    *,
    bridge: TwoRCGBridge,
    out_dir: Optional[Path | str] = None,
    required_symbols: Sequence[str] = (),
    logistics_records: Optional[Any] = None,
    monolithic_debug_calls: int = 0,
) -> M5DeliveryReport: ...
```

- **Inbound `envelope`:** Validated `RCGReferenceEnvelope` (`relation="delivers_settled"`, `intent="assemble_delivery"`) from `delivery_liaison` (`[0_5_4_1_3]`) or `M4` root pass, referencing `@rcg/code/assembled/<root>` and constituent settled node URIs.
- **`M5DeliveryReport` Schema:** `root_name`, `delivery_status` (`VERIFIED_DELIVERED` or `ESCALATED_SOLVED_VS_OPEN`), `delivery_trigger`, `contact_directive="CONTACT: none"`, `root_verified`, `escalation_reason`, `verified_nodes`, `open_nodes`, `total_tests_passed`, `total_tests_run`, `required_symbols`, `missing_required_symbols`, `boundary_audit`, `message_metrics`, `structural_only_caveats`, `conflict_reports`, `m5_llm_calls=0`.

## rcg_reads_and_writes

- **Reads:** Calls `assert_reference_only_envelope(envelope, bridge=bridge)` (`[0_5_1_1_0]`) and `bridge.dereference_rcg_refs` (`[0_5_0_0]`) to fetch settled per-node verified code, `Rung 0` / `structural-only` verdict tiers, `tests_passed` / `tests_total` counts, `repair_rounds_used`, and `CONFLICT_FLAGGED_M3B_VS_M3C` conflict nodes from `[0_5_0]`.
- **Writes:** Updates `@rcg/delivery/<root_name>` node status in `[0_5_0]`, then—strictly as the authorized `outer_door="m5_exit"` exception—atomically writes `stage_05_m5_report.json` and `stage_05_m5_report.md` via `_atomic_write_text` (`tempfile.mkstemp` + `os.replace`) alongside the compiled output module.

## algorithm_and_branching

1. Validate inbound `envelope` via `assert_reference_only_envelope` and dereference settled code, node outcomes, and conflict records via `bridge.dereference_rcg_refs`.
2. Verify `monolithic_debug_calls == 0`; parse assembled code via `ast.parse` (`_defined_top_level_symbols`) to verify all `required_symbols` exist and compute `missing_symbols`.
3. Partition dereferenced node outcomes into sorted `verified_nodes` (behavioral `Rung 0` passes) and `open_nodes` (failing nodes plus missing required symbols); flag any `structural-only` (`certainty_u < 0.70`) nodes explicitly in `structural_only_caveats` rather than silently promoting them as behaviorally verified.
4. Deduplicate `CONFLICT_FLAGGED_M3B_VS_M3C` records by `(node_id, node_name, test_name, error_type, m3b_actual, m3c_expected)`.
5. Invoke `audit_delivery_boundaries(logistics_records)` (`[0_5_4_4_2]`) to populate `boundary_audit` and `message_metrics`.
6. Determine `is_clean_pass = root_verified and not open_nodes and not missing_symbols and not conflict_list and not structural_only_caveats`; set `delivery_status = STATUS_VERIFIED_DELIVERED` if clean else `STATUS_ESCALATED_SOLVED_VS_OPEN`.
7. Render plain-English Markdown (`render_plain_english_report` adhering strictly to prompt-canon wording), export JSON + Markdown atomically if `out_dir` is provided, store `self.last_report`, and return `M5DeliveryReport`.

## edge_cases_and_invariants

- **Zero-LLM Guarantee (`m5_llm_calls == 0`):** Performs strictly deterministic AST symbol scanning, test-count extraction, and template rendering; never calls any neural backend.
- **No Silent Greenwashing:** Unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` disputes, `structural-only` caveats, or missing required symbols unconditionally block `VERIFIED_DELIVERED` and force `ESCALATED_SOLVED_VS_OPEN` with exact failing test/conflict evidence.
- **Atomic Exit-Door Writes:** Temporary files created via `tempfile.mkstemp` in `out_dir` are unlinked on write exception so partial corrupt reports never hit disk.

## design

```yaml
inputs:
  - name: self
    type: M5FinalDeliveryModule
    description: "M5 final delivery module instance."
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Settled delivery_liaison envelope referencing assembled code and outcome nodes."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Central Active RCG hub bridge used to dereference settled @rcg/... artifacts."
  - name: out_dir
    type: Optional[Path]
    default: "None"
    kw_only: true
    description: "Optional run output directory for atomic stage_05_m5_report JSON/MD export."
  - name: required_symbols
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Top-level callable/class symbols required in the delivered module."
  - name: logistics_records
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Logistics bus or exported stage_messages.json transcript for boundary auditing."
  - name: monolithic_debug_calls
    type: int
    default: "0"
    kw_only: true
    description: "Monolithic debug counter; must equal 0 for VERIFIED_DELIVERED."
outputs:
  name: delivery_report
  type: M5DeliveryReport
  description: "Deterministic final delivery and Solved-vs-Open report with boundary audit."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if the inbound settled envelope violates strict reference-only rules."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.audit_delivery_boundaries
    name: audit_delivery_boundaries
    contract: "Supplies BoundaryAuditReport validating zero ETA leaks and reference-only hops."
    description: "Embedded inside M5DeliveryReport."
```

Phase B target: `Research/pyramid_graph_model/mind/m5_final_delivery.py` (`M5FinalDeliveryModule.assemble_delivery_report`; compat `build_m5_delivery_report` + `export_m5_delivery_report`).
