---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.detect_missing_symbol_short_circuit
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: detect_missing_symbol_short_circuit
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/node_0_5_4_2_1_3_detect_missing_symbol_short_circuit/CORE_0_5_4_2_1_3_detect_missing_symbol_short_circuit.md
super_node:
    name: m3b_code_building_and_repair
    path: ../CORE_0_5_4_2_1_m3b_code_building_and_repair.md
sub_nodes: []
---

# CORE 0_5_4_2_1_3 — detect_missing_symbol_short_circuit

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.detect_missing_symbol_short_circuit
- **level:** 5
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3b_code_building_and_repair](../CORE_0_5_4_2_1_m3b_code_building_and_repair.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic Turn-10 fast-path detector (`detect_missing_symbol_short_circuit`) invoked at the front of `run_repair_report_3d_pyramid`. Inspects `M4` failure evidence (`NameError`, `ImportError`, `ModuleNotFoundError`, or `AttributeError` traceback signatures) alongside static AST unbound-name analysis (`_collect_unbound_names`) against known `co-node`, `sub_node`, and standard-library symbols to resolve simple missing-symbol or missing-import mismatches deterministically in `0` GPU calls before escalating to the full 3D Repair Report Pyramid.

## signature_and_data_shapes

```python
def detect_missing_symbol_short_circuit(
    code_str: str,
    *,
    failure_report: str = "",
    target_fn_name: str = "",
    known_symbols: Optional[Set[str]] = None,
    stdlib_import_map: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    ...
```
- `code_str`: Failing Python code under inspection.
- `failure_report`: `M4` traceback / failure evidence text.
- `known_symbols`: Known `co-node` / `sub_node` / module-level symbols expected in scope.
- `stdlib_import_map`: Mapping of common stdlib names (e.g. `re`, `dataclass`, `Enum`, `deque`, `math`) to canonical top-level import lines.
- Return value: `None` when no unambiguous missing-symbol fix applies; otherwise a dict with `reason` (`str`), `missing_symbols` (`List[str]`), `patched_code` (`str`), and `repair_note` (`str`).

## rcg_reads_and_writes

- **Reads:** Uses `known_symbols` resolved from `ActiveRCGCircuit` `1`-hop `co-node` / `sub_node` neighborhoods (`[0_5_0_2]`) and `M4` failure evidence dereferenced from `[0_5_0]`.
- **Writes:** None directly; when a non-`None` short-circuit patch is returned, `run_repair_report_3d_pyramid` records `short_circuited=True` and `rewrite_from_repair_report` persists the patched code into `[0_5_0]`.

## algorithm_and_branching

1. **Traceback Symbol Extraction:** Scan `failure_report` for `NameError: name '<sym>' is not defined`, `ImportError: cannot import name '<sym>'`, and missing `target_fn_name` symbol diagnostics.
2. **AST Unbound-Name Probe:** Run `_collect_unbound_names(code_str, extra_known_globals=known_symbols)` to discover statically unbound names; intersect with `failure_report` cues and `stdlib_import_map`.
3. **Deterministic Patch Synthesis:**
   - If missing symbol is a known standard-library import in `stdlib_import_map` (e.g. `re`, `math`, `dataclass`, `Any`, `List`, `Dict`, `Optional`), prepend the exact missing import line cleanly.
   - If `failure_report` flags a single exact case/typo rename against a unique symbol in `known_symbols` (Levenshtein/SequenceMatcher similarity `>= 0.80` with unambiguous winner), perform AST `Name` replacement.
   - Otherwise (multi-defect logic bug, ambiguous symbol match, or missing `target_fn_name` body), return `None` so `run_repair_report_3d_pyramid` executes the full 3D Repair Report Pyramid.
4. **Post-Patch Guard:** Parse `patched_code` via `ast.parse` and confirm the targeted unbound symbol is resolved.

## edge_cases_and_invariants

- **Zero False-Positive Masking:** Ambiguous symbol matches or errors accompanied by `AssertionError` / behavioral value mismatches return `None`, guaranteeing complex logic bugs never bypass 3D Repair Report.
- **Zero `mix_batch` / LLM Calls:** Strictly deterministic (`O(|code|)` AST pass).
- **SyntaxError Safety:** Unparseable `code_str` returns `None` immediately without throwing.

## design

```yaml
inputs:
  - name: code_str
    type: str
    description: "Failing Python code candidate."
  - name: failure_report
    type: str
    default: '""'
    kw_only: true
    description: "M4 failure report and traceback text."
  - name: target_fn_name
    type: str
    default: '""'
    kw_only: true
    description: "Target callable identifier."
  - name: known_symbols
    type: Optional[Set[str]]
    default: "None"
    kw_only: true
    description: "Known co-node, sub_node, and module globals."
  - name: stdlib_import_map
    type: Optional[Dict[str, str]]
    default: "None"
    kw_only: true
    description: "Optional mapping of stdlib identifier names to canonical import lines."
outputs:
  name: short_circuit_patch
  type: Optional[Dict[str, Any]]
  description: "Resolved missing-symbol patch dict when unambiguous, or None to proceed with 3D Repair Report."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.run_repair_report_3d_pyramid
    name: run_repair_report_3d_pyramid
    contract: "Invokes detect_missing_symbol_short_circuit first before constructing any 3D AST-block matrix."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (`detect_missing_symbol_short_circuit`).
