---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: RCGReferenceEnvelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_1_RCGReferenceEnvelope/CORE_0_5_1_0_1_RCGReferenceEnvelope.md
super_node:
    name: reference_envelope
    path: ../CORE_0_5_1_0_reference_envelope.md
sub_nodes:
    - name: all_refs
      path: node_0_5_1_0_1_0_all_refs/CORE_0_5_1_0_1_0_all_refs.md
    - name: to_audit_dict
      path: node_0_5_1_0_1_1_to_audit_dict/CORE_0_5_1_0_1_1_to_audit_dict.md
    - name: from_audit_dict
      path: node_0_5_1_0_1_2_from_audit_dict/CORE_0_5_1_0_1_2_from_audit_dict.md
---

# CORE 0_5_1_0_1 — RCGReferenceEnvelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reference_envelope](../CORE_0_5_1_0_reference_envelope.md)

## sub_nodes

- [all_refs](node_0_5_1_0_1_0_all_refs/CORE_0_5_1_0_1_0_all_refs.md) — Returns the deterministic, deduplicated, insertion-ordered tuple of all `@rcg/...` node URIs carried by this `RCGReferenceEnvelope` for `O(1)` Hub dereferencing.
- [to_audit_dict](node_0_5_1_0_1_1_to_audit_dict/CORE_0_5_1_0_1_1_to_audit_dict.md) — Serializes an `RCGReferenceEnvelope` into a deterministic, JSON-serializable, 13-key reference-only dictionary for `stage_messages.json` archival and offline auditing.
- [from_audit_dict](node_0_5_1_0_1_2_from_audit_dict/CORE_0_5_1_0_1_2_from_audit_dict.md) — Classmethod reconstructing an `RCGReferenceEnvelope` from a `stage_messages.json` entry while strictly rejecting forbidden payload keys, unknown keys, or invalid URIs.

## definition

Immutable `@dataclass(frozen=True)` reference-only inter-module handoff packet carrying strictly `@rcg/...` node identifiers and closed routing/intent tokens with zero raw payload fields.

## exact_dataclass_schema

Exact 13 frozen attributes (`ENVELOPE_ALLOWED_KEYS`):

| Field | Python Type | Contract & Allowed Values |
|---|---|---|
| `envelope_id` | `str` | Deterministic ID `env_<tick:04d>_<sender_module>_to_<receiver_module>` |
| `sender_module` | `str` | Canonical module ID (`input_analysis`, `operations_coordinating`, `code_builder`, `laboratory`, `final_delivery`, `mindseye`) |
| `sender_ref` | `str` | `@rcg/module/<sender_module>` or `@rcg/liaison/<liaison_name>` |
| `receiver_module` | `str` | Canonical module ID |
| `receiver_ref` | `str` | `@rcg/module/<receiver_module>` or `@rcg/liaison/<liaison_name>` |
| `target_ref` | `str` | Primary `@rcg/...` Hub node URI acted upon by receiver |
| `ref_ids` | `Tuple[str, ...]` | Immutable deduplicated tuple of supporting `@rcg/...` URIs (spec rules, glossary terms, `@rcg/input_analysis/data/*`, `co-node` interfaces, `CONFLICT_FLAGGED_M3B_VS_M3C`, `M4` empirical verdicts/blame refs) |
| `relation` | `str` | Closed allowlist `ALLOWED_ENVELOPE_RELATIONS`: `dispatches`, `supplies_context`, `requests_build`, `requests_repair`, `requests_test_authoring`, `submits_for_verification`, `reports_verdict`, `routes_blame`, `flags_conflict`, `delivers_settled`, `proposes_global`, `updates_ops_state` |
| `intent` | `str` | Closed allowlist `ALLOWED_ENVELOPE_INTENTS` (`^[a-z][a-z0-9_]{1,47}$`): `ingest_complete`, `plan_architecture`, `implement_node`, `repair_node`, `author_tests`, `verify_node`, `revise_beliefs`, `escalate_conflict`, `assemble_delivery`, `checkpoint_ops`, `adjudicate_global` — NEVER free-form prose |
| `control_ref` | `Optional[str]` | Optional `@rcg/ops/...` URI for `M2` wave/budget/scheduling state (`None` or strictly non-ETA/non-budget when `receiver_module == "code_builder"`) |
| `liaison` | `Optional[str]` | Optional canonical `M2` liaison (`implementation_liaison`, `laboratory_liaison`, `delivery_liaison`); permitted ONLY when `sender_module == "operations_coordinating"` |
| `tick` | `int` | Monotonic non-negative logistics bus tick (`>= 0`) |
| `timestamp` | `float` | UTC epoch seconds (`>= 0.0`) |

## immutability_and_no_side_channels

- Declared `@dataclass(frozen=True, slots=True)` so callers CANNOT monkey-patch ad-hoc attributes (such as `env.raw_code = ...` or `env.payload = {...}`) onto an envelope after construction.
- `__post_init__` enforces basic structural immutability (`isinstance(self.ref_ids, tuple)`, `isinstance(self.tick, int) and not isinstance(self.tick, bool) and self.tick >= 0`), while full URI/Hub/ETA validation executes via `assert_reference_only_envelope`.

## design

```yaml
decorator: "dataclass(frozen=True, slots=True)"
inputs:
  - name: envelope_id
    type: str
    description: "Deterministic hop identifier."
  - name: sender_module
    type: str
    description: "Canonical normalized sender module identifier."
  - name: sender_ref
    type: str
    description: "Sender @rcg/module/* or @rcg/liaison/* URI."
  - name: receiver_module
    type: str
    description: "Canonical normalized receiver module identifier."
  - name: receiver_ref
    type: str
    description: "Receiver @rcg/module/* or @rcg/liaison/* URI."
  - name: target_ref
    type: str
    description: "Primary @rcg/... Hub URI targeted by this handoff."
  - name: ref_ids
    type: Tuple[str, ...]
    description: "Immutable deduplicated tuple of supporting @rcg/... Hub URIs."
  - name: relation
    type: str
    description: "Typed connector/handoff relation from ALLOWED_ENVELOPE_RELATIONS."
  - name: intent
    type: str
    description: "Short identifier intent token from ALLOWED_ENVELOPE_INTENTS (never prose)."
  - name: control_ref
    type: Optional[str]
    default: "None"
    description: "Optional @rcg/ops/... scheduling/state node URI."
  - name: liaison
    type: Optional[str]
    default: "None"
    description: "Optional M2 liaison name when dispatched by operations_coordinating."
  - name: tick
    type: int
    default: "0"
    description: "Monotonic logistics bus tick."
  - name: timestamp
    type: float
    default: "0.0"
    description: "UTC epoch timestamp."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "Supplies all registered @rcg/... URIs referenced by target_ref, ref_ids, and control_ref."
sub_nodes:
  - all_refs
  - to_audit_dict
  - from_audit_dict
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (re-exported by `mind_logistics.py`).
