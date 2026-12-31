---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node

1. **Automatic Glossary Ingestion & Anti-Pollution:** Dedicated unit tests (`test_front_door_scanner.py`) verify explicit, natural-language, scoped-override, and symbol definitions are ingested automatically before matching, while structural headings, harness metadata keys, truncated trailing-colon headings, and already-prepended context headers are strictly ignored.
2. **`G3` Scoped Override Isolation:** Registering a narrower scoped override under `scope_A` preserves the `@rcg/global` base definition intact, returns the scoped override inside `scope_A`, and returns only the `@rcg/global` base definition inside unrelated `scope_B` (`0` cross-scope leaks).
3. **Live `RCG 2` Latent Handle Deduplication:** With a backend attached, newly ingested definitions receive live `RCG 2` latent handles and gains, and repeated scans of identical `(term, scope, definition)` tuples trigger `0` redundant backend encode calls.
4. **Canonical `E4b` Formatting & Idempotency:** Prepended blocks render `--- PRIOR NOTES & DEFINITIONS ---`, `Defined Terms:` with `[scope: ...]` tags, and `Prior Notes:` with exact `confidence: X.XX` and `foundational` / `working note` / `unverified draft` / `disputed — needs verification` labels; calling `attach_core_front_door_context` twice is strictly idempotent.
5. **`O(1)` `dereference_rcg_refs` Resolution:** Unit tests verify `TwoRCGBridge.dereference_rcg_refs` resolves `RCGReferenceEnvelope` `@rcg/...` IDs in `O(1)` in memory with `0` GPU encode calls to live 48-layer `RCG 2` KV handles, connected `co-node`/`sub_node` neighborhoods, `[0_5_0_3]` 7-signal certainty `4D` `attention_gain_v1` weights, and propagated `circuit.received_context`.
6. **Raw Intermediate-Artifact Inspection Gate:** On every live run, inspect actual injected `prior_notes_block` payloads, `dereference_rcg_refs` resolved slices, and `stage_01_m1_overview.json` glossary entries to confirm clean definitions, zero self-ingested junk, zero `"Summarize"` wording in `rcg2_project`, and accurate certainty/dispute labels.
