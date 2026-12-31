---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_rcg_uri
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: normalize_rcg_uri
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_2_normalize_rcg_uri/CORE_0_5_1_0_2_normalize_rcg_uri.md
super_node:
    name: reference_envelope
    path: ../CORE_0_5_1_0_reference_envelope.md
sub_nodes: []
---

# CORE 0_5_1_0_2 — normalize_rcg_uri

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_rcg_uri
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reference_envelope](../CORE_0_5_1_0_reference_envelope.md)

## sub_nodes

*(none yet)*

## definition

Validates and canonicalizes a single `@rcg/...` Reflective Call Graph node URI against strict identifier grammar, rejecting raw prose, code snippets, path traversal, and malformed strings.

## algorithm_steps

1. Verify `isinstance(raw_uri, str)`; non-strings raise `ReferenceOnlyViolationError(violation_code="INVALID_RCG_URI", offending_field=field_name)`.
2. Check `RAW_PAYLOAD_IN_URI` FIRST (before space stripping or grammar checks): if `raw_uri` contains control whitespace (`"\n"`, `"\r"`, `"\t"`) OR embedded code/traceback/fenced-block markers (`"Traceback"`, `"def "`, `"class "`, `"import "`, `"return "`, `"raise "`, `"assert "`, `"AssertionError"`, triple backticks ```` ``` ````), raise `ReferenceOnlyViolationError(violation_code="RAW_PAYLOAD_IN_URI", offending_field=field_name, offending_value_preview=raw_uri[:80])`.
3. Check `INVALID_RCG_URI` NEXT: strip leading/trailing ASCII spaces (`raw_uri.strip(" ")`) and reject plain internal ASCII spaces (`" "` in `uri` without raw payload markers), length `> 256`, missing `@rcg/` prefix, bare `@rcg`/`@rcg/`, empty segments (`"//"`), relative traversal (`"."` or `".."`), or characters failing `STRICT_RCG_URI_RE = re.compile(r"^@rcg(?:/[A-Za-z0-9_.-]+)+$")` with `ReferenceOnlyViolationError(violation_code="INVALID_RCG_URI")`.
4. Return the canonical normalized `str` URI.

## rcg_read_write_contract

- **Reads:** Pure string validation (zero `TwoRCGBridge` mutation, zero I/O, zero GPU/LLM calls).
- **Allowed URI Namespaces:** Matches every canonical namespace emitted by `TwoRCGBridge` (`[0_5_0_0]`): `@rcg/input_analysis/*`, `@rcg/input_analysis/data/*`, `@rcg/glossary/*`, `@rcg/ops/*`, `@rcg/plan/*`, `@rcg/code/*`, `@rcg/test/*`, `@rcg/conflict/*`, `@rcg/lab/*`, `@rcg/blame/*`, `@rcg/delivery/*`, `@rcg/self/mind/*`, `@rcg/module/*`, `@rcg/liaison/*`, and `@rcg/node::<id>` (note: if legacy `node::<sym>` IDs are passed with `allow_legacy_colon=False`, callers normalize `node::foo` -> `@rcg/plan/foo` in `TwoRCGBridge` before building envelopes so envelopes stay strictly slash-delimited).

## edge_cases_and_invariants

- Rejects bare `"@rcg"` or `"@rcg/"` (requires at least one path segment after `@rcg/`).
- Rejects `"@rcg/code/foo/../ops/eta"` (`..` segment blocked to prevent namespace traversal).
- Rejects strings > `256` chars so prose sentences cannot be disguised as slash-joined URIs.

## design

```yaml
inputs:
  - name: raw_uri
    type: str
    description: "Candidate @rcg/... URI string to validate and canonicalize."
  - name: field_name
    type: str
    default: '"uri"'
    kw_only: true
    description: "Envelope field name recorded in ReferenceOnlyViolationError if validation fails."
outputs:
  name: canonical_uri
  type: str
  description: "Validated, strictly formatted @rcg/... URI string (<= 256 chars)."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised with RAW_PAYLOAD_IN_URI on newlines/code/traceback tokens, or INVALID_RCG_URI on non-string, wrong prefix, >256 chars, traversal '..', or invalid characters."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
    name: build_reference_envelope
    contract: "Canonicalizes target_ref, ref_ids, sender_ref, receiver_ref, and control_ref."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Re-validates every URI field on every routed envelope."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`normalize_rcg_uri`).
