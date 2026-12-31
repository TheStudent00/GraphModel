---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.attach_core_front_door_context
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: attach_core_front_door_context
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_7_attach_core_front_door_context/CORE_0_5_0_0_1_7_attach_core_front_door_context.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_7 — attach_core_front_door_context

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.attach_core_front_door_context
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [TwoRCGBridge](../CORE_0_5_0_0_1_TwoRCGBridge.md)

## sub_nodes

*(none — leaf node)*

## definition

Universal `<1 ms` front-door context enrichment entrypoint wired at `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M5`. Optionally runs `extract_and_register_glossary_definitions` on the stripped prompt body, invokes `scan_input_glossary_and_rcg_matches`, merges explicit `@rcg/...` matches and focal `circuit.received_context` entries, renders the canonical `E4b` `--- PRIOR NOTES & DEFINITIONS ---` block with certainty/role/dispute tags, and prepends strictly idempotently.

## rcg_reads_and_writes

- **Reads:** `prompt_text`, `exclude_node_ids`, `scope_node_id`, `self.vault.headers`, `self.epistemic.nodes`, `self.circuit.received_context`, plus results of `extract_and_register_glossary_definitions` and `scan_input_glossary_and_rcg_matches`.
- **Writes:** When `ingest_definitions=True`, persists newly extracted glossary terms (and optional `RCG 2` handles) via `extract_and_register_glossary_definitions`; does NOT mutate `prompt_text` in place and returns enriched prompt + diagnostic dict.

## algorithm_and_branching

1. **Idempotency Detection & Strip:** Check `already_prefixed = raw_prompt.lstrip().startswith('--- PRIOR NOTES & DEFINITIONS ---') or raw_prompt.lstrip().startswith('Prior Notes & Definitions:')`. Call `body_for_scan = _strip_prior_notes_header(raw_prompt)`.
2. **Optional Auto-Ingestion & Scan:** If `ingest_definitions` is `True`, run `ingested = self.extract_and_register_glossary_definitions(body_for_scan, scope_node_id=scope_node_id, source_node_id=source_node_id, backend=backend)`. Run `scan = self.scan_input_glossary_and_rcg_matches(body_for_scan or raw_prompt, backend=backend, top_k=top_k, scope_node_id=scope_node_id)`.
3. **Exclusion & Explicit Ref Resolution:** Filter `scan['matched_node_ids']` against `excluded = {str(x) for x in exclude_node_ids if x}` preserving order, then resolve any remaining `scan['rcg_refs']` matching non-falsified `self.vault.headers` keys up to `cap = max(1, int(top_k))`.
4. **Canonical `E4b` Block Formatting:**
   - `Defined Terms:` bullets `- {term}{scope_tag}: {definition}` where `scope_tag = f" [scope: {g['scope']}]"` iff `g.get('is_scoped_override')`.
   - `Prior Notes:` bullets `- [{clean_id}] (confidence: {cert:.2f}, {role_lbl}{disp_lbl}): {summary}`, pulling `summary` from `hdr.anchor_summary` or `ep_st.summary`, `cert` from `ep_st.effective_certainty` or `hdr.certainty_u` (default `0.5`), `role_lbl = 'foundational'` (`cert >= 0.80` or `ep_st.blast_radius >= 0.55`), `'unverified draft'` (`cert < 0.50`), else `'working note'`, and `disp_lbl = f', disputed — needs verification: {reason}'` (or `, disputed — needs verification`) when `ep_st.needs_reevaluation` or `hdr.disputed`/`hdr.needs_verification` is truthy. Append focal `self.circuit.received_context` notes for `scope_node_id` / `matched_node_ids` when populated.
5. **Purity Guard & Return:** Join `'--- PRIOR NOTES & DEFINITIONS ---\n' + '\n'.join(lines)`, assert purity (sanitizing on `ValueError`), keep `enriched_text = raw_prompt` if `already_prefixed` else prepend block, and return `{'enriched_text', 'prior_notes_block', 'matched_glossary', 'matched_rcg_refs', 'matched_node_ids', 'latent_ids', 'latent_gains', 'ingested_glossary', 'scope_node_id'}`.

## edge_cases_and_invariants

- **Strict Idempotency:** Calling `attach_core_front_door_context(first['enriched_text'])` produces identical `enriched_text`, empty `ingested_glossary == []`, and exactly `1` `'--- PRIOR NOTES & DEFINITIONS ---'` header.
- **No Empty Header Emission:** When neither `Defined Terms:` nor `Prior Notes:` has items, `prior_notes_block == ''` and `enriched_text == raw_prompt`.
- **Dispute Transparency:** Any node flagged `needs_reevaluation` or `disputed` renders `, disputed — needs verification` (plus reason) regardless of its base `certainty_u`.

## design

```yaml
inputs:
  - name: prompt_text
    type: str
    kind: positional_or_keyword
    description: "Raw or previously enriched module prompt text."
  - name: backend
    type: Any
    default: null
    kind: positional_or_keyword
    description: "Optional latent backend for live RCG 2 handle resolution."
  - name: top_k
    type: int
    default: 6
    kind: positional_or_keyword
    description: "Maximum prior notes and glossary items to attach."
  - name: exclude_node_ids
    type: Sequence[str]
    default: "()"
    kind: positional_or_keyword
    description: "Node IDs to exclude from Prior Notes (e.g. focal target self-node)."
  - name: ingest_definitions
    type: bool
    default: true
    kind: positional_or_keyword
    description: "Whether to run zero-LLM glossary auto-ingestion before scanning."
  - name: scope_node_id
    type: str
    default: "@rcg/global"
    kind: positional_or_keyword
    description: "Focal @rcg/... scope for G3 glossary lookup and circuit context."
  - name: source_node_id
    type: str
    default: "@rcg/scanner"
    kind: positional_or_keyword
    description: "Provenance @rcg/... node ID recorded for auto-ingested glossary terms."
outputs:
  name: context_packet
  type: Dict[str, Any]
  description: "Dict {enriched_text, prior_notes_block, matched_glossary, matched_rcg_refs, matched_node_ids, latent_ids, latent_gains, ingested_glossary, scope_node_id}."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.extract_and_register_glossary_definitions
    name: extract_and_register_glossary_definitions
    contract: "Auto-ingests stripped prompt definitions before matching."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.scan_input_glossary_and_rcg_matches
    name: scan_input_glossary_and_rcg_matches
    contract: "Resolves scoped glossary terms, prior nodes, and RCG 2 latent handles."
```

```python
def attach_core_front_door_context(
    self,
    prompt_text: str,
    backend: Any = None,
    top_k: int = 6,
    exclude_node_ids: Sequence[str] = (),
    ingest_definitions: bool = True,
    scope_node_id: str = "@rcg/global",
    source_node_id: str = "@rcg/scanner",
) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
