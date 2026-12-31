---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.audit_delivery_boundaries
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: audit_delivery_boundaries
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_4_m5_final_delivery/node_0_5_4_4_2_audit_delivery_boundaries/CORE_0_5_4_4_2_audit_delivery_boundaries.md
super_node:
    name: m5_final_delivery
    path: ../CORE_0_5_4_4_m5_final_delivery.md
sub_nodes: []
---

# CORE 0_5_4_4_2 — audit_delivery_boundaries

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.audit_delivery_boundaries
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m5_final_delivery](../CORE_0_5_4_4_m5_final_delivery.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic zero-LLM boundary and envelope auditor verifying `assert_reference_only_envelope` conformance across every internal `stage_messages.json` record, `0` `ETA` or budget-ledger leaks into `M3` prompts or messages, strict `M2` coordinator scope (zero code/repair intrusions), and `m4_llm_calls == 0` / `m5_llm_calls == 0`.

## signature_and_data_shapes

```python
def audit_delivery_boundaries(
    logistics_source: Optional[Any],
    *,
    m4_llm_calls: int = 0,
    m5_llm_calls: int = 0,
    stage_messages_path: Optional[Path | str] = None,
) -> BoundaryAuditReport: ...
```

- **Inputs:** Live `MindLogisticsBus`, exported `dict` (`{"messages": [...], "proposals": [...]}`), or path to `stage_messages.json`, plus runtime LLM call counters `m4_llm_calls` and `m5_llm_calls`.
- **Return `BoundaryAuditReport` Fields:** `all_boundaries_held` (`bool`), `zero_eta_leaks_to_m3` (`bool`), `reference_only_envelopes_valid` (`bool`), `m3_messages_checked`, `m3_eta_items_stripped`, `direct_m3_m4_messages`, `m2_work_order_or_escalation_messages`, `m2_code_repair_intrusions`, `mindseye_proposals_total`, `mindseye_proposals_approved`, `mindseye_proposals_rejected`, `total_messages`, `violations` (`List[str]`), `audit_note` (`str`).

## rcg_reads_and_writes

- **Reads:** Inspects exported `MindLogisticsBus` records or `stage_messages.json`, runs `RCGReferenceEnvelope.from_audit_dict` + `assert_reference_only_envelope` (`[0_5_1_1_0]`) on every internal inter-module message, and runs `strip_eta_from_payload` / `strip_eta_from_text` on every message targeting `code_builder` (`M3`).
- **Writes:** Pure read-only deterministic auditor; returns `BoundaryAuditReport` for inclusion inside `M5DeliveryReport` (`[0_5_4_4_0_0]`) and never mutates `[0_5_0]` or bus history.

## algorithm_and_branching

1. Extract normalized `(messages, proposals)` lists from `logistics_source` or `stage_messages_path` JSON (`_extract_bus_records`).
2. Check LLM isolation counters: if `m4_llm_calls != 0` or `m5_llm_calls != 0`, append explicit violation strings and mark `all_boundaries_held = False`.
3. Iterate over every internal message record:
   - Reconstruct and validate envelope entries via `assert_reference_only_envelope` (`[0_5_1_1_0]`), catching `ReferenceOnlyViolationError` into `violations` and setting `reference_only_envelopes_valid = False`.
   - For `receiver == MODULE_M3`, verify `eta_stripped` is `True` and confirm `strip_eta_from_payload` and `strip_eta_from_text` report `0` residual leaks (`zero_eta_leaks_to_m3`).
   - Count direct `M3 <-> M4` peer loop hops (`routed_via == "direct_contact"`).
   - For `sender == MODULE_M2`, scan `kind.lower()` against `_INTRUSION_KIND_TOKENS` (`("repair", "patch", "code_design", "decompose")`) and flag any scope intrusion into `violations`.
4. Tally `MindsEye` proposals (`approved`, `rejected`, `total`), compute `all_boundaries_held = zero_eta_leaks and reference_only_envelopes_valid and m2_intrusions == 0 and m4_llm_calls == 0 and m5_llm_calls == 0 and not violations`, and return `BoundaryAuditReport`.

## edge_cases_and_invariants

- **Zero False Passes on Empty or Corrupt Transcripts:** Missing `eta_stripped` flags on `M3` messages or raw payload keys inside `stage_messages.json` immediately trigger violation strings rather than passing silently.
- **Outer-Door Distinction:** Only `M1` entry (`m1_entry`) and `M5` exit (`m5_exit`) outer-door records are exempt from internal envelope serialization; every internal `M1..M5` hop MUST pass `assert_reference_only_envelope`.
- **Zero LLM Calls:** Strictly deterministic AST/regex/schema check (`0` LLM tokens).

## design

```yaml
inputs:
  - name: logistics_source
    type: Optional[Any]
    description: "MindLogisticsBus instance, exported dict, or None when reading from stage_messages_path."
  - name: m4_llm_calls
    type: int
    default: "0"
    kw_only: true
    description: "Observed M4 LLM call count (must equal 0)."
  - name: m5_llm_calls
    type: int
    default: "0"
    kw_only: true
    description: "Observed M5 LLM call count (must equal 0)."
  - name: stage_messages_path
    type: Optional[Path]
    default: "None"
    kw_only: true
    description: "Optional disk path to stage_messages.json for offline transcript verification."
outputs:
  name: boundary_audit
  type: BoundaryAuditReport
  description: "Deterministic audit record of reference-only envelopes, ETA firewall, M2 scope, and LLM counts."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Validates every internal message entry from stage_messages.json."
    description: "Rejects raw payload leaks and ETA firewall breaches."
```

Phase B target: `Research/pyramid_graph_model/mind/m5_final_delivery.py` (`audit_delivery_boundaries`; compat `audit_logistics_boundaries` in `m5_delivery_report.py`).
