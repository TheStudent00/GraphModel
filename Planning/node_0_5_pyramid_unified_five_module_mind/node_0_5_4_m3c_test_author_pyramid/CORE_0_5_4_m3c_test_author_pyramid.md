---
id: graph_model.pyramid_unified_five_module_mind.m3c_test_author_pyramid
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m3c_test_author_pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_m3c_test_author_pyramid/CORE_0_5_4_m3c_test_author_pyramid.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: author_node_io_cases
      designation: code (method)
      in_file: true
    - name: build_scoped_spec_pyramid
      designation: code (method)
      in_file: true
    - name: build_emit_prompt
      designation: code (function)
      in_file: true
    - name: validate_emitted_io_cases
      designation: code (function)
      in_file: true
---

# CORE 0_5_4 — m3c_test_author_pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.m3c_test_author_pyramid
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- author_node_io_cases — code (method) *(has_core: false)*
- build_scoped_spec_pyramid — code (method) *(has_core: false)*
- build_emit_prompt — code (function) *(has_core: false)*
- validate_emitted_io_cases — code (function) *(has_core: false)*

## definition

Node-scoped `M3C` Test Authoring Pyramid (`Research/pyramid_graph_model/m3c_test_author_pyramid.py`) wired directly into the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]`) so it queries `ActiveRCGCircuit` and propagated `circuit.received_context` (eliminating any raw bypass), authors executable behavioral `IO_CASES` for every callable `node` (both top-level entrypoints and behavioral helper `sub_node`s) strictly from connected specification rules, `co-node` interface connectors, and isolated `M1` verbatim data `sub_node`s, and writes `M3B`-vs-`M3C` disagreements back into the Active RCG as explicit typed conflict `node`s and `RCGConnector` edges feeding deterministic `M4` Laboratory verification with zero held-out test leakage.

## contracts_and_invariants

1. **Central Active RCG Hub Read/Write Contract (Zero Bypass):**
   - **Direct `ActiveRCGCircuit` Querying:** Wire `M3C` directly into `ActiveRCGCircuit` (via `[0_5_1]` + `[0_5_9]`) so every authoring pass reads the target `node`'s connected specification rules, `M1` isolated verbatim data `sub_node`s (`@rcg/input_analysis/data/*`), `co-node` interface connectors, and multi-hop propagated `circuit.received_context` directly from the Active RCG rather than bypassing via standalone raw dictionaries.
   - **Typed Conflict Write-Back:** When `M3B`'s implementation and `M3C`'s authored expectations disagree without an authoritative `M1` worked example or `Rung 0` witness, `M3C` writes the disagreement directly back into the Active RCG as an explicit typed `CONFLICT_FLAGGED_M3B_VS_M3C` conflict `node` and typed `RCGConnector` edge instead of silently dropping failing tests to force a green status.
2. **Node-Scoped Specification Grounding:** Provide each individual `node` strictly its own logical specification handle(s) plus the global `M1` apex, `1`-hop `co-node` interface connectors, and matching isolated `M1` verbatim data `sub_node`s pulled from `ActiveRCGCircuit` — reserving multi-section `UP -> DOWN` pyramids for genuine multi-section `node`s to eliminate redundant whole-spec fan-out.
3. **Behavioral Coverage for Both Top-Level and Helper `sub_node`s:** Author concrete behavioral `IO_CASES` for top-level entrypoints AND behavioral helper `sub_node`s (including both component methods and standalone helper functions) so broken helper logic cannot pass silently on syntax-only gates.
4. **Canonical `V6`/`B3`/`E4b` Prompt Purity & Exact Spec Fidelity:** All `M3C` `UP`/`DOWN` mix ops inherit canonical `V6`/`B3` + `Conflict:` / `PRIOR NOTES & DEFINITIONS` anti-overwrite wording (zero `"summary"`/`"summarize"`, zero internal jargon; prompt JSON payloads use `description`). Emitted `IO_CASES` must respect exact specification lexical, grammar, compound-identifier, operator, boundary, and exception-class rules rather than dropping parts of inputs or inventing unsupported expectations.

## design

```yaml
inline:
  author_node_io_cases:
    description: author_node_io_cases (code (method)) defined inside m3c_test_author_pyramid.
  build_scoped_spec_pyramid:
    description: build_scoped_spec_pyramid (code (method)) defined inside m3c_test_author_pyramid.
  build_emit_prompt:
    description: build_emit_prompt (code (function)) defined inside m3c_test_author_pyramid.
  validate_emitted_io_cases:
    description: validate_emitted_io_cases (code (function)) defined inside m3c_test_author_pyramid.
```
